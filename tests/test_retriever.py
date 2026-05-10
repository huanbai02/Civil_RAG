"""Tests for FAISS vector store construction and retrieval behavior.

The tests use the deterministic hash embedding model so they can run without
network access or external model downloads.
"""
from pathlib import Path

import pytest

from src.data.load_articles import load_articles
from src.retrieval.embedding_model import SimpleHashEmbeddingModel
from src.retrieval.retriever import ArticleRetriever
from src.retrieval.vectorstore import (
    FaissVectorStoreManager,
    VectorStoreConfig,
    expand_query_for_embedding,
    lexical_relevance_score,
    query_phrases,
)


def _build_test_manager(tmp_path: Path) -> FaissVectorStoreManager:
    """Create a vector-store manager with local temporary persistence paths."""
    return FaissVectorStoreManager(
        VectorStoreConfig(
            index_path=tmp_path / "civil_code.faiss",
            articles_path=tmp_path / "civil_code_articles.json",
            metadata_path=tmp_path / "civil_code_metadata.json",
        ),
        embedding_model=SimpleHashEmbeddingModel(dimension=64),
    )


def test_vectorstore_build_search_save_and_load(tmp_path: Path):
    """A small local index should build, retrieve, save, and reload correctly."""
    articles = load_articles(Path("data/processed/civil_code_articles.json"))[:20]
    manager = _build_test_manager(tmp_path)

    store = manager.build(articles)
    results = manager.search(store, query="民事主体合法权益", top_k=3)
    manager.save(store)
    loaded_store = manager.load()

    assert len(results) == 3
    assert manager.config.index_path.exists()
    assert manager.config.articles_path.exists()
    assert manager.config.metadata_path.exists()
    assert len(loaded_store.articles) == len(articles)


def test_query_expansion_and_phrase_boost_for_oral_contract():
    """Oral-contract wording should receive transparent retrieval-only hints."""
    query = "口头约定的合同有效吗？"
    expanded_query = expand_query_for_embedding(query)
    phrases = query_phrases(query)
    document = "当事人订立合同，可以采用书面形式、口头形式或者其他形式。"

    assert "口头形式" in expanded_query
    assert "订立合同" in phrases
    assert lexical_relevance_score(query, document) > 0


def test_article_retriever_rejects_invalid_inputs(tmp_path: Path):
    """Invalid retrieval inputs should fail before reaching later RAG layers."""
    articles = load_articles(Path("data/processed/civil_code_articles.json"))[:5]
    manager = _build_test_manager(tmp_path)
    store = manager.build(articles)
    retriever = ArticleRetriever(store=store, manager=manager)

    with pytest.raises(ValueError, match="must not be empty"):
        retriever.retrieve("   ", top_k=3)
    with pytest.raises(ValueError, match="positive integer"):
        retriever.retrieve("合同", top_k=0)
