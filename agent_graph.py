"""LangGraph implementation of the controlled Agentic RAG workflow."""

import logging
from typing import Any, Dict, List, Optional, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

import config_data as config
from agentic_rag import AgenticRAGResult, AgenticRAGService, KnowledgeBaseSearchTool
from vector_stores import VectorStoreService

logger = logging.getLogger(__name__)


class AgentGraphState(TypedDict, total=False):
    question: str
    history_text: str
    current_query: str
    retrieval_filters: Dict[str, Any]
    docs: List[Document]
    answer: str
    route_decision: Dict[str, Any]
    grade: Dict[str, Any]
    verification: Dict[str, Any]
    knowledge_sufficient: bool
    rewrite_count: int
    retrieval_attempts: List[Dict[str, Any]]
    graph_path: List[str]
    agent_info: Dict[str, Any]


class AgentGraphRAGService(AgenticRAGService):
    """LangGraph-backed RAG workflow.

    The individual node behavior intentionally reuses AgenticRAGService helpers
    so LangGraph and the fallback implementation stay behaviorally aligned.
    """

    def __init__(self, vector_store: VectorStoreService, llm):
        super().__init__(vector_store, llm)
        self.search_tool = KnowledgeBaseSearchTool(vector_store)
        self.graph = self._build_graph()

    def run(
        self,
        question: str,
        history_text: str = "",
        retrieval_filters: Optional[Dict[str, Any]] = None,
    ) -> AgenticRAGResult:
        initial_state: AgentGraphState = {
            "question": question,
            "history_text": history_text,
            "retrieval_filters": retrieval_filters or {},
            "current_query": question,
            "docs": [],
            "answer": "",
            "knowledge_sufficient": False,
            "rewrite_count": 0,
            "retrieval_attempts": [],
            "graph_path": [],
        }
        final_state = self.graph.invoke(initial_state)
        agent_info = self._build_agent_info(final_state)
        return AgenticRAGResult(
            answer=final_state.get("answer", ""),
            sources=final_state.get("docs", []) if final_state.get("knowledge_sufficient") else [],
            rewritten_query=final_state.get("current_query"),
            knowledge_sufficient=bool(final_state.get("knowledge_sufficient")),
            agent_info=agent_info,
        )

    def _build_graph(self):
        workflow = StateGraph(AgentGraphState)
        workflow.add_node("route", self._route_node)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("grade", self._grade_node)
        workflow.add_node("rewrite", self._rewrite_node)
        workflow.add_node("generate", self._generate_node)
        workflow.add_node("verify", self._verify_node)

        workflow.add_edge(START, "route")
        workflow.add_conditional_edges(
            "route",
            self._route_next,
            {
                "retrieve": "retrieve",
                "generate": "generate",
            },
        )
        workflow.add_edge("retrieve", "grade")
        workflow.add_conditional_edges(
            "grade",
            self._grade_next,
            {
                "rewrite": "rewrite",
                "generate": "generate",
            },
        )
        workflow.add_edge("rewrite", "retrieve")
        workflow.add_edge("generate", "verify")
        workflow.add_conditional_edges(
            "verify",
            self._verify_next,
            {
                "verify": "verify",
                "end": END,
            },
        )
        return workflow.compile()

    def _route_node(self, state: AgentGraphState) -> Dict[str, Any]:
        route = self._route(state["question"], state.get("history_text", ""))
        return {
            "route_decision": route,
            "current_query": state["question"],
            "graph_path": self._append_path(state, "route"),
        }

    def _retrieve_node(self, state: AgentGraphState) -> Dict[str, Any]:
        query = state.get("current_query") or state["question"]
        docs = self.search_tool.run(query, state.get("retrieval_filters", {}))
        attempts = list(state.get("retrieval_attempts", []))
        attempts.append({
            "attempt": len(attempts) + 1,
            "query": query,
            "doc_count": len(docs),
        })
        return {
            "docs": docs,
            "retrieval_attempts": attempts,
            "graph_path": self._append_path(state, "retrieve"),
        }

    def _grade_node(self, state: AgentGraphState) -> Dict[str, Any]:
        grade = self._grade_documents(
            state["question"],
            state.get("current_query") or state["question"],
            state.get("docs", []),
        )
        attempts = list(state.get("retrieval_attempts", []))
        if attempts:
            attempts[-1]["relevant"] = bool(grade.get("relevant"))
            attempts[-1]["reason"] = grade.get("reason", "")
        return {
            "grade": grade,
            "retrieval_attempts": attempts,
            "knowledge_sufficient": bool(state.get("docs")) and bool(grade.get("relevant")),
            "graph_path": self._append_path(state, "grade"),
        }

    def _rewrite_node(self, state: AgentGraphState) -> Dict[str, Any]:
        rewrite_count = int(state.get("rewrite_count", 0)) + 1
        query = self._rewrite_query(
            state["question"],
            state.get("history_text", ""),
            previous_query=state.get("current_query", ""),
            grade_reason=state.get("grade", {}).get("reason", ""),
        )
        return {
            "current_query": query,
            "rewrite_count": rewrite_count,
            "graph_path": self._append_path(state, "rewrite"),
        }

    def _generate_node(self, state: AgentGraphState) -> Dict[str, Any]:
        if not state.get("route_decision", {}).get("need_retrieval", True):
            answer = self._generate_without_retrieval(state["question"], state.get("history_text", ""))
            knowledge_sufficient = True
        else:
            knowledge_sufficient = bool(state.get("docs")) and bool(state.get("grade", {}).get("relevant"))
            answer = self._generate_answer(
                state["question"],
                state.get("history_text", ""),
                state.get("current_query") or state["question"],
                state.get("docs", []),
                knowledge_sufficient,
            )
        return {
            "answer": answer,
            "knowledge_sufficient": knowledge_sufficient,
            "graph_path": self._append_path(state, "generate"),
        }

    def _verify_node(self, state: AgentGraphState) -> Dict[str, Any]:
        if not state.get("route_decision", {}).get("need_retrieval", True):
            return {
                "verification": {"supported": True, "reason": "无需知识库检索，已直接回答"},
                "graph_path": self._append_path(state, "verify"),
            }

        verification = self._verify_answer(
            state["question"],
            state.get("answer", ""),
            state.get("docs", []),
            bool(state.get("knowledge_sufficient")),
        )
        updates: Dict[str, Any] = {
            "verification": verification,
            "graph_path": self._append_path(state, "verify"),
        }

        if state.get("knowledge_sufficient") and not verification.get("supported"):
            retry_count = int(state.get("agent_info", {}).get("verification_retry_count", 0))
            if retry_count == 0:
                answer = self._generate_conservative_answer(
                    state["question"],
                    state.get("history_text", ""),
                    state.get("current_query") or state["question"],
                    state.get("docs", []),
                )
                updates["answer"] = answer
                updates["agent_info"] = {"verification_retry_count": 1}
            else:
                updates["answer"] = self._generate_fallback_answer(state["question"], state.get("history_text", ""))
                updates["knowledge_sufficient"] = False
        return updates

    @staticmethod
    def _route_next(state: AgentGraphState) -> str:
        if state.get("route_decision", {}).get("need_retrieval", True):
            return "retrieve"
        return "generate"

    @staticmethod
    def _grade_next(state: AgentGraphState) -> str:
        if state.get("grade", {}).get("relevant"):
            return "generate"
        if int(state.get("rewrite_count", 0)) < config.agentic_max_rewrites:
            return "rewrite"
        return "generate"

    @staticmethod
    def _verify_next(state: AgentGraphState) -> str:
        verification = state.get("verification", {})
        if verification.get("supported", False):
            return "end"
        if state.get("knowledge_sufficient") and int(state.get("agent_info", {}).get("verification_retry_count", 0)) == 1:
            return "verify"
        return "end"

    @staticmethod
    def _append_path(state: AgentGraphState, node_name: str) -> List[str]:
        return list(state.get("graph_path", [])) + [node_name]

    @staticmethod
    def _build_agent_info(state: AgentGraphState) -> Dict[str, Any]:
        verification = state.get("verification") or {}
        agent_info = {
            "graph_enabled": True,
            "graph_path": state.get("graph_path", []),
            "route_decision": state.get("route_decision", {}),
            "retrieval_filters": state.get("retrieval_filters", {}),
            "retrieval_attempts": state.get("retrieval_attempts", []),
            "rewrite_count": state.get("rewrite_count", 0),
            "verification_passed": bool(verification.get("supported", False)),
            "verification_reason": verification.get("reason", ""),
        }
        if state.get("agent_info", {}).get("verification_retry_count"):
            agent_info["verification_retry"] = {
                "count": state["agent_info"]["verification_retry_count"],
                "reason": verification.get("reason", ""),
            }
        return agent_info
