"""High-level retriever API for Civil Code article search.

This retrieval-layer module turns the lower-level FAISS manager into a simple
query interface for future RAG strategies and demo code. It returns typed
retrieved articles only; it does not build prompts, call LLMs, or interpret legal
outcomes.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from src.config import get_settings
from src.schemas import RetrievedArticle

from .embedding_model import create_embedding_model
from .vectorstore import FaissVectorStore, FaissVectorStoreManager, VectorStoreConfig


@dataclass
class RetrieverResult:
    """Structured payload returned by one retrieval call."""

    query: str
    top_k: int
    retrieved_articles: List[RetrievedArticle]


class ArticleRetriever:
    """Query-facing retriever backed by a loaded FAISS vector store."""

    def __init__(self, store: FaissVectorStore, manager: FaissVectorStoreManager) -> None:
        """Store vector-store dependencies needed for future search calls.

        Args:
            store: Loaded FAISS index and ordered article records.
            manager: Manager that owns embedding and reranking behavior.
        """
        self.store = store
        self.manager = manager

    def retrieve(self, query: str, top_k: int = 5) -> RetrieverResult:
        """Retrieve top-k Civil Code articles for a user question.

        Args:
            query: User question or search phrase.
            top_k: Number of article-level results to return.

        Returns:
            A typed retrieval payload containing the original query and ranked
            article evidence. Empty queries are rejected by validation here so
            later RAG layers do not receive ambiguous retrieval state.

        Raises:
            ValueError: If query is empty or top_k is not positive.
        """
        normalized_query = query.strip()
        if not normalized_query:
            raise ValueError("Retrieval query must not be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        search_results = self.manager.search(self.store, query=normalized_query, top_k=top_k)
        retrieved_articles = [result.to_retrieved_article() for result in search_results]
        return RetrieverResult(
            query=normalized_query,
            top_k=top_k,
            retrieved_articles=retrieved_articles,
        )


def load_default_retriever(
    index_path: Optional[Path] = None,
    articles_path: Optional[Path] = None,
    metadata_path: Optional[Path] = None,
) -> ArticleRetriever:
    """Load the project-configured retriever from persisted files.

    Args:
        index_path: Optional override for the FAISS index path.
        articles_path: Optional override for processed article JSON.
        metadata_path: Optional override for vector-store metadata JSON.

    Returns:
        An ``ArticleRetriever`` ready for query-time retrieval.

    Notes:
        Missing or corrupt persisted files should fail fast. Retrieval without a
        matching index/article pair would risk returning unsupported citations.
    """
    settings = get_settings()
    resolved_articles_path = articles_path or settings.resolve_path(f"{settings.paths.vectorstore_dir}/civil_code_articles.json")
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
    return ArticleRetriever(store=store, manager=manager)
