"""测试 FAISS 向量库构建和检索行为。

测试使用确定性 hash embedding 模型，因此不依赖网络或外部模型下载。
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
    """使用本地临时持久化路径创建向量库管理器。"""
    return FaissVectorStoreManager(
        VectorStoreConfig(
            index_path=tmp_path / "civil_code.faiss",
            articles_path=tmp_path / "civil_code_articles.json",
            metadata_path=tmp_path / "civil_code_metadata.json",
        ),
        embedding_model=SimpleHashEmbeddingModel(dimension=64),
    )


def test_vectorstore_build_search_save_and_load(tmp_path: Path):
    """小型本地 index 应能正确构建、检索、保存和重新加载。"""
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
    """口头合同表述应获得透明的检索专用提示词。"""
    query = "口头约定的合同有效吗？"
    expanded_query = expand_query_for_embedding(query)
    phrases = query_phrases(query)
    document = "当事人订立合同，可以采用书面形式、口头形式或者其他形式。"

    assert "口头形式" in expanded_query
    assert "订立合同" in phrases
    assert lexical_relevance_score(query, document) > 0


def test_article_retriever_rejects_invalid_inputs(tmp_path: Path):
    """非法检索输入应在进入后续 RAG 层前失败。"""
    articles = load_articles(Path("data/processed/civil_code_articles.json"))[:5]
    manager = _build_test_manager(tmp_path)
    store = manager.build(articles)
    retriever = ArticleRetriever(store=store, manager=manager)

    with pytest.raises(ValueError, match="不能为空"):
        retriever.retrieve("   ", top_k=3)
    with pytest.raises(ValueError, match="正整数"):
        retriever.retrieve("合同", top_k=0)
