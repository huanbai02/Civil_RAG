"""测试轻量 BM25 法条检索器。"""
from __future__ import annotations

from src.retrieval.bm25_retriever import BM25ArticleRetriever, tokenize_for_bm25
from src.retrieval.retriever import load_default_retriever
from src.schemas import CivilCodeArticle, RetrievedArticle


def _articles() -> list[CivilCodeArticle]:
    """构造 BM25 测试使用的小型法条集合。"""
    return [
        CivilCodeArticle(
            article_id="article_0135",
            article_number="第一百三十五条",
            article_number_int=135,
            article_text="民事法律行为可以采用书面形式、口头形式或者其他形式。",
            book="第一编 总则",
        ),
        CivilCodeArticle(
            article_id="article_0469",
            article_number="第四百六十九条",
            article_number_int=469,
            article_text="当事人订立合同，可以采用书面形式、口头形式或者其他形式。",
            book="第三编 合同",
        ),
        CivilCodeArticle(
            article_id="article_1019",
            article_number="第一千零一十九条",
            article_number_int=1019,
            article_text="任何组织或者个人不得以丑化、污损，或者利用信息技术手段伪造等方式侵害他人的肖像权。",
            book="第四编 人格权",
        ),
    ]


def test_bm25_retriever_recalls_target_article_by_keywords():
    """BM25 应能根据口头合同关键词召回合同形式法条。"""
    retriever = BM25ArticleRetriever(_articles())

    result = retriever.retrieve("口头约定的合同有效吗？", top_k=2)

    assert result.query == "口头约定的合同有效吗？"
    assert len(result.retrieved_articles) <= 2
    assert result.retrieved_articles[0].article_number == "第四百六十九条"
    assert result.retrieved_articles[0].metadata["retrieval_source"] == "bm25"


def test_bm25_retriever_rejects_empty_query_and_invalid_top_k():
    """空 query 和非正 top-k 应清晰失败。"""
    retriever = BM25ArticleRetriever(_articles())

    import pytest

    with pytest.raises(ValueError, match="不能为空"):
        retriever.retrieve("   ", top_k=3)
    with pytest.raises(ValueError, match="正整数"):
        retriever.retrieve("合同", top_k=0)


def test_bm25_retriever_returns_retrieved_article_schema_and_limits_top_k():
    """BM25 返回结果应兼容 RetrievedArticle，且数量不超过 top-k。"""
    retriever = BM25ArticleRetriever(_articles())

    result = retriever.retrieve("肖像权", top_k=1)

    assert len(result.retrieved_articles) == 1
    assert isinstance(result.retrieved_articles[0], RetrievedArticle)
    assert result.retrieved_articles[0].article_number == "第一千零一十九条"


def test_bm25_retriever_deduplicates_duplicate_articles():
    """输入存在重复法条时，检索结果不应重复返回同一 article_number。"""
    articles = _articles() + [_articles()[1]]
    retriever = BM25ArticleRetriever(articles)

    result = retriever.retrieve("合同 口头形式", top_k=5)
    article_numbers = [article.article_number for article in result.retrieved_articles]

    assert len(article_numbers) == len(set(article_numbers))


def test_load_default_retriever_bm25_mode_skips_dense_dependencies(monkeypatch):
    """显式选择 BM25 时不应初始化 embedding 模型或加载 FAISS index。"""
    calls = {"embedding": 0, "faiss_manager": 0, "bm25": 0}

    class FakeSettings:
        class Paths:
            vectorstore_dir = "outputs/vectorstore"

        class Retrieval:
            mode = "dense"
            embedding_model_name = "fake-embedding"
            normalize_embeddings = True
            dense_candidate_k = 20
            bm25_candidate_k = 20
            rrf_k = 60

        paths = Paths()
        retrieval = Retrieval()

        def resolve_path(self, relative_path: str):
            return relative_path

    def fake_bm25_loader(articles_path):
        calls["bm25"] += 1
        return "bm25-retriever"

    monkeypatch.setattr("src.retrieval.retriever.get_settings", lambda: FakeSettings())
    monkeypatch.setattr("src.retrieval.retriever.load_bm25_retriever", fake_bm25_loader)

    retriever = load_default_retriever(retrieval_mode="bm25")

    assert retriever == "bm25-retriever"
    assert calls == {"embedding": 0, "faiss_manager": 0, "bm25": 1}


def test_tokenize_for_bm25_contains_chinese_ngrams_and_ascii_terms():
    """轻量 tokenizer 应保留中文 n-gram 和英文/数字片段。"""
    tokens = tokenize_for_bm25("BM25 检索 第四百六十九条 口头合同")

    assert "bm25" in tokens
    assert "口头" in tokens
    assert "合同" in tokens
    assert "第四百六十九条" in tokens
