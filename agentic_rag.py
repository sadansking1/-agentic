"""Agentic-lite RAG workflow.

This module keeps the agentic decision loop outside api.py so the project can
later move the same nodes into LangGraph with less churn.
"""

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document

import config_data as config
from hybrid_search import HybridSearchService
from vector_stores import VectorStoreService

logger = logging.getLogger(__name__)


@dataclass
class AgenticRAGResult:
    answer: str
    sources: List[Document] = field(default_factory=list)
    rewritten_query: Optional[str] = None
    knowledge_sufficient: bool = False
    agent_info: Dict[str, Any] = field(default_factory=dict)


class KnowledgeBaseSearchTool:
    """Tool wrapper around the strengthened vector-store retrieval path."""

    name = "knowledge_base_search"
    description = "Search the local knowledge base with query rewrite, score filtering, and reranking."

    def __init__(self, vector_store: VectorStoreService):
        self.vector_store = vector_store
        self.hybrid_search = HybridSearchService(vector_store)

    def run(self, query: str, filters: Optional[Dict[str, Any]] = None) -> List[Document]:
        return self.hybrid_search.ranked_search(query, filters)


class AgenticRAGService:
    """A controlled Agentic-lite RAG loop without LangGraph dependency."""

    def __init__(self, vector_store: VectorStoreService, llm):
        self.vector_store = vector_store
        self.llm = llm
        self.search_tool = KnowledgeBaseSearchTool(vector_store)

    def run(
        self,
        question: str,
        history_text: str = "",
        retrieval_filters: Optional[Dict[str, Any]] = None,
    ) -> AgenticRAGResult:
        retrieval_filters = retrieval_filters or {}
        history_text = self._truncate_text(history_text, config.context_history_max_chars)
        route = self._route(question, history_text)
        agent_info: Dict[str, Any] = {
            "route_decision": route,
            "retrieval_attempts": [],
            "rewrite_count": 0,
            "verification_passed": None,
            "verification_reason": "",
            "retrieval_filters": retrieval_filters,
        }

        if not route.get("need_retrieval", True):
            answer = self._generate_without_retrieval(question, history_text)
            agent_info["verification_passed"] = True
            agent_info["verification_reason"] = "无需知识库检索，已直接回答"
            return AgenticRAGResult(
                answer=answer,
                sources=[],
                rewritten_query=None,
                knowledge_sufficient=True,
                agent_info=agent_info,
            )

        query = self._rewrite_query(question, history_text)
        docs: List[Document] = []
        grade = {"relevant": False, "reason": "尚未检索"}

        for attempt in range(config.agentic_max_rewrites + 1):
            if attempt > 0:
                query = self._rewrite_query(question, history_text, previous_query=query, grade_reason=grade.get("reason", ""))
                agent_info["rewrite_count"] += 1

            docs = self.search_tool.run(query, retrieval_filters)
            grade = self._grade_documents(question, query, docs)
            agent_info["retrieval_attempts"].append({
                "attempt": attempt + 1,
                "query": query,
                "doc_count": len(docs),
                "relevant": bool(grade.get("relevant")),
                "reason": grade.get("reason", ""),
            })

            if grade.get("relevant"):
                break

        knowledge_sufficient = bool(docs) and bool(grade.get("relevant"))
        answer = self._generate_answer(question, history_text, query, docs, knowledge_sufficient)

        verification = self._verify_answer(question, answer, docs, knowledge_sufficient)
        agent_info["verification_passed"] = bool(verification.get("supported"))
        agent_info["verification_reason"] = verification.get("reason", "")

        if knowledge_sufficient and not verification.get("supported"):
            answer = self._generate_conservative_answer(question, history_text, query, docs)
            second_verification = self._verify_answer(question, answer, docs, knowledge_sufficient)
            agent_info["verification_retry"] = {
                "passed": bool(second_verification.get("supported")),
                "reason": second_verification.get("reason", ""),
            }
            if not second_verification.get("supported"):
                answer = self._generate_fallback_answer(question, history_text)
                knowledge_sufficient = False

        return AgenticRAGResult(
            answer=answer,
            sources=docs if knowledge_sufficient else [],
            rewritten_query=query,
            knowledge_sufficient=knowledge_sufficient,
            agent_info=agent_info,
        )

    def _route(self, question: str, history_text: str) -> Dict[str, Any]:
        prompt = f"""你是智能客服 RAG 系统的路由节点。请判断当前用户问题是否需要检索知识库。

无需检索的情况：问候、感谢、闲聊、让你介绍自己、翻译、改写、总结、通用写作、常识解释、模型自身能力可以直接回答且不依赖企业知识库的问题。
需要检索的情况：询问企业知识库中的文档、规则、政策、产品说明、业务流程、内部标准、具体事实，或历史对话指代的是知识库内容。

只输出 JSON，不要输出解释文字：
{{"need_retrieval": true, "reason": "简短原因"}}

【历史对话】
{history_text or "无"}

【用户问题】
{question}
"""
        data = self._invoke_json(prompt, {"need_retrieval": True, "reason": "路由失败，默认检索"})
        return {
            "need_retrieval": bool(data.get("need_retrieval", True)),
            "reason": str(data.get("reason", ""))[:200],
        }

    def _rewrite_query(
        self,
        question: str,
        history_text: str,
        previous_query: str = "",
        grade_reason: str = "",
    ) -> str:
        if not config.enable_query_rewrite:
            return question

        retry_instruction = ""
        if previous_query:
            retry_instruction = f"""
上一次检索查询：{previous_query}
上一次检索不足原因：{grade_reason}
请换一种更具体、更适合召回知识库内容的表达。"""

        prompt = f"""请将用户问题改写为适合知识库向量检索的一句话查询。
要求：
1. 保留用户真正想查的实体、条件和约束。
2. 如果历史对话能补全指代，请补全指代。
3. 不要编造用户没有问到的新实体。
4. 只输出改写后的查询，不要解释。
{retry_instruction}

【历史对话】
{history_text or "无"}

【用户问题】
{question}
"""
        try:
            rewritten = self._invoke_text(prompt).strip().strip('"').strip("'")
            return rewritten[:300] if rewritten else question
        except Exception as e:
            logger.warning(f"问题改写失败，使用原问题检索: {str(e)}")
            return question

    def _grade_documents(self, question: str, query: str, docs: List[Document]) -> Dict[str, Any]:
        if not docs:
            return {"relevant": False, "reason": "没有检索到超过阈值的知识库内容"}

        source_text = self._format_sources(docs, max_chars=config.context_grade_max_chars)
        prompt = f"""你是 RAG 检索结果评估节点。请判断检索结果是否足够回答用户问题。

判断标准：
1. 只要 sources 能支持回答核心问题，就 relevant=true。
2. 如果 sources 只是泛泛相关、缺少具体信息、主题不匹配，则 relevant=false。
3. 只输出 JSON，不要输出解释文字。

JSON 格式：
{{"relevant": true, "reason": "简短原因"}}

【用户问题】
{question}

【检索查询】
{query}

【sources】
{source_text}
"""
        data = self._invoke_json(prompt, {"relevant": bool(docs), "reason": "grader 失败，按检索结果存在处理"})
        return {
            "relevant": bool(data.get("relevant", False)),
            "reason": str(data.get("reason", ""))[:300],
        }

    def _generate_answer(
        self,
        question: str,
        history_text: str,
        query: str,
        docs: List[Document],
        knowledge_sufficient: bool,
    ) -> str:
        context = self._format_sources(docs, max_chars=config.context_sources_max_chars) if knowledge_sufficient else "无足够相关的知识库内容"
        if knowledge_sufficient:
            answer_policy = "请优先基于 sources 回答，并保持简洁、专业。关键结论后必须标注来源编号，例如 [source 1]。如果补充常识，必须明确区分知识库内容和常识补充。"
        else:
            answer_policy = "请先用一句话说明知识库中没有足够具体的信息支撑这个问题。然后从宏观层面给出简洁常识性回答，控制在 150-300 字，最多 4 个要点；不要编造具体事实、数字、流程或来源。"

        prompt = f"""你是一个专业的智能客服助手。

【sources】
{context}

【历史对话】
{history_text or "无"}

【当前问题】
{question}

【检索查询】
{query}

【回答要求】
{answer_policy}
"""
        return self._invoke_text(prompt)

    def _generate_without_retrieval(self, question: str, history_text: str) -> str:
        prompt = f"""你是一个专业的智能客服助手。当前问题无需检索知识库，请直接、简洁、礼貌地回答。
只输出给用户看的最终答案，不要输出 content=、additional_kwargs、response_metadata、token_usage、模型名、调用日志或任何内部字段。

【历史对话】
{history_text or "无"}

【当前问题】
{question}
"""
        return self._invoke_text(prompt)

    def _generate_conservative_answer(self, question: str, history_text: str, query: str, docs: List[Document]) -> str:
        prompt = f"""请重新生成一个更保守的答案。
要求：
1. 只能使用 sources 中能直接支撑的信息。
2. 不要添加 sources 中没有的具体事实、数字、承诺或流程。
3. 关键结论后必须标注来源编号，例如 [source 1]。
4. 如果 sources 不足，请明确说明不足。

【sources】
{self._format_sources(docs, max_chars=config.context_sources_max_chars)}

【历史对话】
{history_text or "无"}

【当前问题】
{question}

【检索查询】
{query}
"""
        return self._invoke_text(prompt)

    def _generate_fallback_answer(self, question: str, history_text: str) -> str:
        prompt = f"""请回答用户问题，但必须先用一句话说明知识库没有足够具体信息支撑该问题。
随后只能做宏观常识说明，控制在 150-300 字，最多 4 个要点；不要编造具体事实、数字、流程或来源。

【历史对话】
{history_text or "无"}

【当前问题】
{question}
"""
        return self._invoke_text(prompt)

    def _verify_answer(
        self,
        question: str,
        answer: str,
        docs: List[Document],
        knowledge_sufficient: bool,
    ) -> Dict[str, Any]:
        if not knowledge_sufficient:
            return {"supported": True, "reason": "知识库不足路径允许宏观常识回答"}
        if not docs:
            return {"supported": False, "reason": "没有 sources 支撑答案"}

        prompt = f"""你是 RAG 答案校验节点。请判断答案中的具体事实、规则、流程、数字或承诺是否被 sources 支撑。

判断标准：
1. 如果答案核心内容都能从 sources 得到支撑，supported=true。
2. 如果答案包含 sources 中没有的具体事实、数字、承诺、流程，supported=false。
3. 常见礼貌用语无需 sources 支撑。
4. 只输出 JSON，不要输出解释文字。

JSON 格式：
{{"supported": true, "reason": "简短原因"}}

【用户问题】
{question}

【答案】
{answer}

【sources】
{self._format_sources(docs, max_chars=config.context_verify_max_chars)}
"""
        data = self._invoke_json(prompt, {"supported": False, "reason": "verify 失败，按未支撑处理"})
        return {
            "supported": bool(data.get("supported", False)),
            "reason": str(data.get("reason", ""))[:300],
        }

    def _invoke_json(self, prompt: str, fallback: Dict[str, Any]) -> Dict[str, Any]:
        try:
            raw = self._invoke_text(prompt).strip()
            return self._parse_json_object(raw, fallback)
        except Exception as e:
            logger.warning(f"LLM JSON 节点调用失败: {str(e)}")
            return fallback

    def _invoke_text(self, prompt: str) -> str:
        """Return only user-visible text from either chat messages or plain LLM strings."""
        response = self.llm.invoke(prompt)
        content = getattr(response, "content", response)
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    parts.append(str(item.get("text") or item.get("content") or ""))
                else:
                    parts.append(str(item))
            content = "".join(parts)
        return str(content).strip()

    @staticmethod
    def _parse_json_object(raw: str, fallback: Dict[str, Any]) -> Dict[str, Any]:
        try:
            return json.loads(raw)
        except Exception:
            start = raw.find("{")
            end = raw.rfind("}")
            if start >= 0 and end > start:
                try:
                    return json.loads(raw[start:end + 1])
                except Exception:
                    return fallback
            return fallback

    @staticmethod
    @staticmethod
    def _truncate_text(text: str, max_chars: int) -> str:
        if not text or len(text) <= max_chars:
            return text
        return text[-max_chars:]

    @staticmethod
    def _format_sources(docs: List[Document], max_chars: int = 3500) -> str:
        parts = []
        current_len = 0
        for i, doc in enumerate(docs, start=1):
            metadata = doc.metadata or {}
            header = (
                f"[source {i}] 文件={metadata.get('source', '未知')}, "
                f"chunk={metadata.get('chunk_id', '?')}/{metadata.get('chunk_count', '?')}, "
                f"vector_score={metadata.get('vector_score', 'N/A')}, "
                f"keyword_score={metadata.get('keyword_score', 'N/A')}, "
                f"hybrid_score={metadata.get('hybrid_score', 'N/A')}, "
                f"rerank_score={metadata.get('rerank_score', 'N/A')}"
            )
            content = doc.page_content or ""
            if len(content) > config.context_source_max_chars:
                content = content[:config.context_source_max_chars].rstrip() + "\n...[truncated]"
            text = f"{header}\n{content}\n"
            if current_len + len(text) > max_chars:
                break
            parts.append(text)
            current_len += len(text)
        return "\n".join(parts) if parts else "无"
