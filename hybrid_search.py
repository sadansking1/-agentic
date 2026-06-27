"""Lightweight hybrid retrieval with metadata filtering.

This keeps FAISS as the primary vector store and adds a local keyword path for
exact-ish matches such as policy names, error codes, contract numbers, and
section titles. It is intentionally small so the project can move toward a
business-style RAG flow without introducing Elasticsearch or another service.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

from langchain_core.documents import Document

import config_data as config


@dataclass
class SearchCandidate:
    doc: Document
    vector_score: float = 0.0
    keyword_score: float = 0.0
    hybrid_score: float = 0.0
    rerank_score: Optional[float] = None


class HybridSearchService:
    """FAISS vector retrieval + local keyword retrieval + metadata filters."""

    ACCESS_LEVELS = {
        "public": 0,
        "internal": 1,
        "restricted": 2,
        "confidential": 3,
    }

    def __init__(self, vector_store_service):
        self.vector_store_service = vector_store_service

    def ranked_search(self, query: str, filters: Optional[Dict[str, Any]] = None) -> List[Document]:
        filters = filters or {}
        candidates: Dict[str, SearchCandidate] = {}

        for doc, score in self._vector_candidates(query):
            if not self._metadata_matches(doc.metadata or {}, filters):
                continue
            key = self._candidate_key(doc)
            candidate = candidates.setdefault(key, SearchCandidate(doc=doc))
            candidate.vector_score = max(candidate.vector_score, score)

        for doc, score in self._keyword_candidates(query, filters):
            key = self._candidate_key(doc)
            candidate = candidates.setdefault(key, SearchCandidate(doc=doc))
            candidate.keyword_score = max(candidate.keyword_score, score)

        ranked = []
        for candidate in candidates.values():
            candidate.hybrid_score = self._hybrid_score(candidate)
            if self._passes_threshold(candidate):
                ranked.append(candidate)

        ranked.sort(key=lambda item: item.hybrid_score, reverse=True)
        ranked = ranked[: config.hybrid_max_rerank_candidates]

        if config.enable_reranker and ranked:
            ranked = self._rerank(query, ranked)

        top_k = config.rerank_top_k or config.k
        return [self._copy_doc_with_scores(candidate) for candidate in ranked[:top_k]]

    def _vector_candidates(self, query: str) -> List[Tuple[Document, float]]:
        return self.vector_store_service.similarity_search_with_scores(
            query,
            config.retrieval_candidate_k,
        )

    def _keyword_candidates(self, query: str, filters: Dict[str, Any]) -> List[Tuple[Document, float]]:
        query_terms = self._tokenize(query)
        if not query_terms:
            return []

        scored: List[Tuple[Document, float]] = []
        for doc in self._iter_documents():
            metadata = doc.metadata or {}
            if metadata.get("source") == "init":
                continue
            if not self._metadata_matches(metadata, filters):
                continue

            score = self._keyword_score(query, query_terms, doc)
            if score >= config.hybrid_keyword_score_threshold:
                scored.append((doc, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[: config.keyword_candidate_k]

    def _iter_documents(self) -> Iterable[Document]:
        docstore = getattr(self.vector_store_service.vector_store, "docstore", None)
        values = getattr(docstore, "_dict", {}).values() if docstore is not None else []
        for doc in values:
            if isinstance(doc, Document):
                yield doc

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        text = (text or "").lower()
        words = re.findall(r"[a-z0-9_]+", text)
        cjk_chars = re.findall(r"[\u4e00-\u9fff]", text)
        cjk_bigrams = [cjk_chars[i] + cjk_chars[i + 1] for i in range(len(cjk_chars) - 1)]
        return words + cjk_bigrams + cjk_chars

    def _keyword_score(self, query: str, query_terms: List[str], doc: Document) -> float:
        metadata = doc.metadata or {}
        metadata_text = " ".join(
            str(metadata.get(field, ""))
            for field in ("source", "title", "section_title", "heading_path", "doc_type", "business_domain")
        )
        text = f"{metadata_text}\n{doc.page_content or ''}"
        doc_terms = set(self._tokenize(text))
        if not doc_terms:
            return 0.0

        query_set = set(query_terms)
        matched = sum(1 for term in query_set if term in doc_terms)
        score = matched / max(len(query_set), 1)

        compact_query = re.sub(r"\s+", "", query or "").lower()
        compact_text = re.sub(r"\s+", "", text).lower()
        if len(compact_query) >= 2 and compact_query in compact_text:
            score += 0.25

        return max(0.0, min(1.0, score))

    def _hybrid_score(self, candidate: SearchCandidate) -> float:
        vector_part = config.hybrid_vector_weight * candidate.vector_score
        keyword_part = config.hybrid_keyword_weight * candidate.keyword_score
        return max(0.0, min(1.0, vector_part + keyword_part))

    @staticmethod
    def _passes_threshold(candidate: SearchCandidate) -> bool:
        return (
            candidate.vector_score >= config.retrieval_score_threshold
            or candidate.keyword_score >= config.hybrid_keyword_score_threshold
        )

    def _rerank(self, query: str, candidates: List[SearchCandidate]) -> List[SearchCandidate]:
        pairs = [(candidate.doc, candidate.hybrid_score) for candidate in candidates]
        reranked = self.vector_store_service._rerank(query, pairs)
        by_key = {self._candidate_key(candidate.doc): candidate for candidate in candidates}

        result: List[SearchCandidate] = []
        for doc, _score, rerank_score in reranked:
            candidate = by_key.get(self._candidate_key(doc))
            if candidate is None:
                continue
            candidate.rerank_score = rerank_score
            result.append(candidate)
        return result or candidates

    @staticmethod
    def _metadata_matches(metadata: Dict[str, Any], filters: Dict[str, Any]) -> bool:
        status = filters.get("status") or "active"
        if status and str(metadata.get("status", "active")) != str(status):
            return False

        today = datetime.now().date().isoformat()
        effective_date = metadata.get("effective_date")
        expire_date = metadata.get("expire_date")
        if effective_date and str(effective_date) > today:
            return False
        if expire_date and str(expire_date) < today:
            return False

        tenant_id = filters.get("tenant_id")
        if tenant_id:
            doc_tenant = str(metadata.get("tenant_id", "public"))
            include_public = bool(filters.get("include_public", True))
            if doc_tenant != str(tenant_id) and not (include_public and doc_tenant == "public"):
                return False

        for field in ("department", "doc_type", "business_domain"):
            expected = filters.get(field)
            if expected and expected != "all" and str(metadata.get(field, "general")) != str(expected):
                return False

        expected_tags = HybridSearchService._as_list(filters.get("tags"))
        if expected_tags:
            doc_tags = set(HybridSearchService._as_list(metadata.get("tags")))
            if not doc_tags.intersection(expected_tags):
                return False

        allowed_roles = set(HybridSearchService._as_list(metadata.get("allowed_roles")))
        user_roles = set(HybridSearchService._as_list(filters.get("user_roles")))
        if allowed_roles and not allowed_roles.intersection(user_roles):
            return False

        doc_level = str(metadata.get("access_level", "public")).lower()
        user_level = str(filters.get("user_access_level", "public")).lower()
        doc_rank = HybridSearchService.ACCESS_LEVELS.get(doc_level, 0)
        user_rank = HybridSearchService.ACCESS_LEVELS.get(user_level, 0)
        if doc_rank > user_rank and not allowed_roles.intersection(user_roles):
            return False

        return True

    @staticmethod
    def _as_list(value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            items = re.split(r"[,，\s]+", value)
            return [item.strip() for item in items if item.strip()]
        if isinstance(value, (list, tuple, set)):
            return [str(item).strip() for item in value if str(item).strip()]
        return [str(value).strip()]

    @staticmethod
    def _candidate_key(doc: Document) -> str:
        metadata = doc.metadata or {}
        parts = [
            metadata.get("doc_id"),
            metadata.get("md5"),
            metadata.get("source"),
            metadata.get("chunk_id"),
            metadata.get("page"),
        ]
        key = "|".join(str(part) for part in parts if part is not None)
        return key or str(id(doc))

    @staticmethod
    def _copy_doc_with_scores(candidate: SearchCandidate) -> Document:
        metadata = dict(candidate.doc.metadata or {})
        metadata["vector_score"] = round(float(candidate.vector_score), 4)
        metadata["keyword_score"] = round(float(candidate.keyword_score), 4)
        metadata["hybrid_score"] = round(float(candidate.hybrid_score), 4)
        if candidate.rerank_score is not None:
            metadata["rerank_score"] = round(float(candidate.rerank_score), 4)
        return Document(page_content=candidate.doc.page_content, metadata=metadata)
