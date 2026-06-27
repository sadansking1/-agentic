"""向量存储服务 - 使用 FAISS 支持持久化"""

import logging
import os
import threading
from typing import Dict, List, Optional, Tuple
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever

logger = logging.getLogger(__name__)


class VectorStoreService:
    """FAISS 向量存储服务"""

    def __init__(self, embedding: Optional[Embeddings] = None):
        """初始化向量存储"""
        import config_data as config

        if embedding is None:
            from service_factory import EmbeddingFactory
            embedding = EmbeddingFactory.create_embedding(config.embedding_model)

        self.embedding = embedding
        self.config = config
        self.index_path = config.faiss_index_path
        self._reranker = None
        self._reranker_failed = False
        self._lock = threading.RLock()

        # 加载或创建 FAISS 索引
        self.vector_store = self._load_or_create_index()

        logger.info(f"向量存储服务初始化完成，路径: {self.index_path}")

    def _load_or_create_index(self) -> FAISS:
        """加载现有索引或创建新索引"""
        import time
        index_file = os.path.join(self.index_path, "index.faiss")
        pickle_file = os.path.join(self.index_path, "index.pkl")

        if os.path.exists(index_file) and os.path.exists(pickle_file):
            if not self.config.allow_dangerous_faiss_deserialization:
                logger.warning(
                    "检测到现有 FAISS pickle 索引，但已禁用危险反序列化；将创建空索引。"
                    "如确认索引来自可信来源，可设置 ALLOW_DANGEROUS_FAISS_DESERIALIZATION=true。"
                )
            else:
                try:
                    logger.info("加载现有 FAISS 索引...")
                    vector_store = FAISS.load_local(
                        self.index_path,
                        self.embedding,
                        allow_dangerous_deserialization=True
                    )
                    logger.info("FAISS 索引加载成功")
                    return vector_store
                except Exception as e:
                    logger.error(f"加载索引失败: {str(e)}，创建新索引")

        # 创建空索引（带重试）
        logger.info("创建新的 FAISS 索引...")
        last_error = None
        for attempt in range(3):
            try:
                return FAISS.from_texts(
                    ["init document"],
                    self.embedding,
                    metadatas=[{"source": "init", "create_time": "2024-01-01"}]
                )
            except Exception as e:
                last_error = e
                logger.warning(f"创建索引失败 (尝试 {attempt+1}/3): {str(e)[:200]}")
                if attempt < 2:
                    logger.info("等待 3 秒后重试...")
                    time.sleep(3)

        raise RuntimeError(
            f"无法创建 FAISS 索引 (Ollama embedding 不可用): {str(last_error)[:300]}\n"
            f"请确认:\n"
            f"  1. Ollama 正在运行: ollama serve\n"
            f"  2. embedding 模型已下载: ollama pull nomic-embed-text:latest\n"
            f"  3. 没有代理拦截本地请求 (检查 HTTP_PROXY 环境变量)"
        )

    def add_documents(self, texts: List[str], metadatas: Optional[List[dict]] = None):
        """添加文档到向量存储"""
        if not texts:
            return

        # 创建Document对象
        documents = []
        for i, text in enumerate(texts):
            metadata = metadatas[i] if metadatas and i < len(metadatas) else {}
            documents.append(Document(page_content=text, metadata=metadata))

        with self._lock:
            # 添加到FAISS
            if self.vector_store:
                # 添加新文档
                self.vector_store.add_documents(documents)
            else:
                # 创建新索引
                self.vector_store = FAISS.from_documents(documents, self.embedding)

            # 持久化保存
            self._save_index()

        logger.info(f"成功添加 {len(texts)} 个文档")

    def _save_index(self):
        """保存索引到磁盘"""
        with self._lock:
            try:
                os.makedirs(self.index_path, exist_ok=True)
                self.vector_store.save_local(self.index_path)
                logger.info(f"索引已保存到: {self.index_path}")
            except Exception as e:
                logger.error(f"保存索引失败: {str(e)}")
                raise

    def get_retriever(self) -> BaseRetriever:
        """获取检索器"""
        return self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.config.k}
        )

    def similarity_search(self, query: str, k: int = None) -> List[Document]:
        """相似度搜索"""
        k = k or self.config.k
        return [
            doc for doc in self.vector_store.similarity_search(query, k=k)
            if doc.metadata.get("source") != "init"
        ]

    def similarity_search_with_scores(self, query: str, k: int = None) -> List[Tuple[Document, float]]:
        """返回带 0-1 相关性分数的候选文档。"""
        k = k or self.config.retrieval_candidate_k
        try:
            results = self.vector_store.similarity_search_with_relevance_scores(query, k=k)
        except Exception as e:
            logger.warning(f"相关性分数检索失败，降级使用距离分数: {str(e)}")
            raw_results = self.vector_store.similarity_search_with_score(query, k=k)
            results = [
                (doc, 1.0 / (1.0 + float(distance)))
                for doc, distance in raw_results
            ]

        scored_docs = []
        for doc, score in results:
            if doc.metadata.get("source") == "init":
                continue
            score = max(0.0, min(1.0, float(score)))
            scored_docs.append((doc, score))
        return scored_docs

    def ranked_search(self, query: str) -> List[Document]:
        """先召回候选文档，再按配置进行阈值过滤和 rerank。"""
        candidates = self.similarity_search_with_scores(query, self.config.retrieval_candidate_k)
        threshold = self.config.retrieval_score_threshold
        relevant_candidates = [
            (doc, score)
            for doc, score in candidates
            if score >= threshold
        ]

        if not relevant_candidates:
            return []

        ranked = relevant_candidates
        if self.config.enable_reranker:
            ranked = self._rerank(query, relevant_candidates)
        else:
            ranked = [
                (doc, vector_score, None)
                for doc, vector_score in relevant_candidates
            ]

        top_k = self.config.rerank_top_k or self.config.k
        return [
            self._copy_doc_with_scores(doc, vector_score, rerank_score)
            for doc, vector_score, rerank_score in ranked[:top_k]
        ]

    def _rerank(self, query: str, candidates: List[Tuple[Document, float]]) -> List[Tuple[Document, float, Optional[float]]]:
        reranker = self._get_reranker()
        if reranker is None:
            return [
                (doc, vector_score, None)
                for doc, vector_score in candidates
            ]

        try:
            pairs = [(query, doc.page_content) for doc, _ in candidates]
            rerank_scores = reranker.predict(pairs)
            ranked = [
                (doc, vector_score, float(rerank_score))
                for (doc, vector_score), rerank_score in zip(candidates, rerank_scores)
            ]
            ranked.sort(key=lambda item: item[2], reverse=True)
            return ranked
        except Exception as e:
            logger.warning(f"reranker 排序失败，降级使用向量分数: {str(e)}")
            return [
                (doc, vector_score, None)
                for doc, vector_score in candidates
            ]

    def _get_reranker(self):
        if self._reranker is not None:
            return self._reranker
        if self._reranker_failed:
            return None

        try:
            from sentence_transformers import CrossEncoder
            logger.info(f"加载 reranker 模型: {self.config.reranker_model}")
            self._reranker = CrossEncoder(self.config.reranker_model)
            return self._reranker
        except Exception as e:
            self._reranker_failed = True
            logger.warning(f"reranker 不可用，降级使用向量检索排序: {str(e)}")
            return None

    @staticmethod
    def _copy_doc_with_scores(doc: Document, vector_score: float, rerank_score: Optional[float]) -> Document:
        metadata = dict(doc.metadata)
        metadata["vector_score"] = round(float(vector_score), 4)
        if rerank_score is not None:
            metadata["rerank_score"] = round(float(rerank_score), 4)
        return Document(page_content=doc.page_content, metadata=metadata)

    def get_collection_size(self) -> int:
        """获取集合大小"""
        try:
            total = self.vector_store.index.ntotal
            init_count = sum(
                1
                for doc in self.vector_store.docstore._dict.values()
                if doc.metadata.get("source") == "init"
            )
            return max(total - init_count, 0)
        except Exception:
            return 0

    def iter_documents(self) -> List[Document]:
        """Return all non-init documents currently stored in FAISS."""
        try:
            return [
                doc
                for doc in self.vector_store.docstore._dict.values()
                if doc.metadata.get("source") != "init"
            ]
        except Exception:
            return []

    def list_documents(self) -> List[Dict]:
        """Aggregate chunk metadata into document-level records."""
        documents: Dict[str, Dict] = {}
        for doc in self.iter_documents():
            metadata = doc.metadata or {}
            doc_id = metadata.get("doc_id") or metadata.get("md5") or metadata.get("source")
            if not doc_id:
                continue
            record = documents.setdefault(
                str(doc_id),
                {
                    "doc_id": doc_id,
                    "source": metadata.get("source"),
                    "file_name": metadata.get("file_name", metadata.get("source")),
                    "file_type": metadata.get("file_type"),
                    "tenant_id": metadata.get("tenant_id", "public"),
                    "department": metadata.get("department", "general"),
                    "doc_type": metadata.get("doc_type", "general"),
                    "business_domain": metadata.get("business_domain", "general"),
                    "tags": metadata.get("tags", []),
                    "version": metadata.get("version", "v1"),
                    "status": metadata.get("status", "active"),
                    "access_level": metadata.get("access_level", "public"),
                    "created_at": metadata.get("created_at") or metadata.get("create_time"),
                    "updated_at": metadata.get("updated_at"),
                    "md5": metadata.get("md5"),
                    "chunk_count": 0,
                },
            )
            record["chunk_count"] += 1
        return sorted(documents.values(), key=lambda item: str(item.get("created_at") or ""), reverse=True)

    def delete_document_by_doc_id(self, doc_id: str) -> Dict:
        """Delete one logical document and rebuild the local FAISS index."""
        with self._lock:
            all_docs = self.iter_documents()
            removed = [
                doc for doc in all_docs
                if str(doc.metadata.get("doc_id") or doc.metadata.get("md5") or doc.metadata.get("source")) == str(doc_id)
            ]
            if not removed:
                return {"deleted": False, "removed_chunks": 0, "removed_md5": []}

            remaining = [
                doc for doc in all_docs
                if str(doc.metadata.get("doc_id") or doc.metadata.get("md5") or doc.metadata.get("source")) != str(doc_id)
            ]
            removed_md5 = sorted({
                str(doc.metadata.get("md5"))
                for doc in removed
                if doc.metadata.get("md5")
            })

            if remaining:
                self.vector_store = FAISS.from_documents(remaining, self.embedding)
            else:
                self.vector_store = FAISS.from_texts(
                    ["init document"],
                    self.embedding,
                    metadatas=[{"source": "init", "create_time": "2024-01-01"}]
                )
            self._save_index()
            return {"deleted": True, "removed_chunks": len(removed), "removed_md5": removed_md5}

    def delete_all_documents(self):
        """删除所有文档"""
        with self._lock:
            try:
                # 删除索引文件
                import shutil
                if os.path.exists(self.index_path):
                    shutil.rmtree(self.index_path)
                    os.makedirs(self.index_path, exist_ok=True)

                # 重新创建空索引
                self.vector_store = FAISS.from_texts(
                    ["init document"],
                    self.embedding,
                    metadatas=[{"source": "init", "create_time": "2024-01-01"}]
                )
                self._save_index()

                logger.info("已删除所有文档并重建索引")
            except Exception as e:
                logger.error(f"删除所有文档失败: {str(e)}")
                raise


# 测试函数
def test_vector_store():
    """测试向量存储服务"""
    print("测试向量存储服务...")

    service = VectorStoreService()
    print(f"集合大小: {service.get_collection_size()}")

    # 添加测试文档
    service.add_documents(
        ["测试文档1内容", "测试文档2内容"],
        [{"source": "test1.txt"}, {"source": "test2.txt"}]
    )
    print(f"添加后集合大小: {service.get_collection_size()}")

    # 获取检索器
    retriever = service.get_retriever()
    print(f"检索器类型: {type(retriever).__name__}")

    # 测试检索
    results = retriever.invoke("测试")
    print(f"检索结果数量: {len(results)}")

    # 清理测试数据
    service.delete_all_documents()
    print(f"清理后集合大小: {service.get_collection_size()}")

    print("\n所有测试通过!")


if __name__ == "__main__":
    test_vector_store()
