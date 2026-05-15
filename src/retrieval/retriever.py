"""民法典法条检索的高层 API。

本检索层模块把较底层的 FAISS manager 封装成简单查询接口，供 RAG 策略和 demo 调用。
模块只返回类型明确的检索法条，不构建 prompt、不调用 LLM，也不解释法律结果。
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

from src.config import get_settings
from src.schemas import RetrievedArticle

from .bm25_retriever import load_bm25_retriever
from .base import RetrieverResult
from .hybrid_retriever import create_retriever_by_mode

if TYPE_CHECKING:
    from .vectorstore import FaissVectorStore, FaissVectorStoreManager

from .embedding_model import create_embedding_model
from .vectorstore import FaissVectorStoreManager, VectorStoreConfig



class ArticleRetriever:
    """面向查询的检索器，底层使用已加载的 FAISS 向量库。"""

    def __init__(self, store: FaissVectorStore, manager: FaissVectorStoreManager) -> None:
        """保存后续检索所需的向量库依赖。

        参数：
            store: 已加载的 FAISS index 和有序法条记录。
            manager: 负责 embedding 和重排行为的管理器。
        """
        self.store = store
        self.manager = manager

    def retrieve(self, query: str, top_k: int = 5) -> RetrieverResult:
        """根据用户问题检索 top-k 民法典法条。

        参数：
            query: 用户问题或检索短语。
            top_k: 返回的法条级结果数量。

        返回：
            包含原始问题和排序后法条证据的检索结果。空问题会在这里被拒绝，
            避免后续 RAG 层收到语义不明确的检索状态。

        异常：
            ValueError: query 为空，或 top_k 不是正整数。
        """
        normalized_query = query.strip()
        if not normalized_query:
            raise ValueError("检索问题不能为空。")
        if top_k <= 0:
            raise ValueError("top_k 必须是正整数。")

        search_results = self.manager.search(self.store, query=normalized_query, top_k=top_k)
        retrieved_articles = [result.to_retrieved_article() for result in search_results]
        for article in retrieved_articles:
            article.metadata.setdefault("retrieval_source", "dense")
        return RetrieverResult(
            query=normalized_query,
            top_k=top_k,
            retrieved_articles=retrieved_articles,
        )


def load_default_retriever(
    index_path: Optional[Path] = None,
    articles_path: Optional[Path] = None,
    metadata_path: Optional[Path] = None,
    retrieval_mode: Optional[str] = None,
):
    """从持久化文件加载项目默认检索器。

    参数：
        index_path: 可选的 FAISS index 路径覆盖值。
        articles_path: 可选的向量库法条 JSON 路径覆盖值。
        metadata_path: 可选的向量库元数据 JSON 路径覆盖值。

    返回：
        可直接用于查询的 ``ArticleRetriever``。

    说明：
        缺失或损坏的持久化文件应快速失败。没有匹配的 index / article pair 时继续检索，
        会带来返回无依据引用的风险。
    """
    settings = get_settings()
    mode = (retrieval_mode or settings.retrieval.mode).strip().lower()
    resolved_articles_path = articles_path or settings.resolve_path(f"{settings.paths.vectorstore_dir}/civil_code_articles.json")
    if mode == "bm25":
        return load_bm25_retriever(resolved_articles_path)

    resolved_index_path = index_path or settings.resolve_path(f"{settings.paths.vectorstore_dir}/civil_code.faiss")
    resolved_metadata_path = metadata_path or settings.resolve_path(f"{settings.paths.vectorstore_dir}/civil_code_metadata.json")
    embedding_model = create_embedding_model(
        settings.retrieval.embedding_model_name,
        settings.retrieval.normalize_embeddings,
    )
    manager = FaissVectorStoreManager(
        VectorStoreConfig(
            index_path=resolved_index_path,
            articles_path=resolved_articles_path,
            metadata_path=resolved_metadata_path,
        ),
        embedding_model=embedding_model,
    )
    store = manager.load()
    dense_retriever = ArticleRetriever(store=store, manager=manager)
    if mode == "dense":
        return dense_retriever
    bm25_retriever = load_bm25_retriever(resolved_articles_path)
    return create_retriever_by_mode(
        mode,
        dense_retriever=dense_retriever,
        bm25_retriever=bm25_retriever,
        dense_candidate_k=settings.retrieval.dense_candidate_k,
        bm25_candidate_k=settings.retrieval.bm25_candidate_k,
        rrf_k=settings.retrieval.rrf_k,
    )
