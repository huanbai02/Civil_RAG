"""测试 dense / BM25 / hybrid 检索模式。"""
from __future__ import annotations

from dataclasses import dataclass

import pytest

from src.retrieval.hybrid_retriever import HybridArticleRetriever, create_retriever_by_mode, reciprocal_rank_fusion
from src.retrieval.base import RetrieverResult
from src.schemas import RetrievedArticle


def _retrieved(number: str, number_int: int, score: float, source: str) -> RetrievedArticle:
    """构造 hybrid 测试所需的检索结果。"""
    return RetrievedArticle(
        article_id=f"article_{number_int:04d}",
        article_number=number,
        article_number_int=number_int,
        article_text=f"{number} 测试正文",
        score=score,
        metadata={"retrieval_source": source},
    )


@dataclass
class FakeRetriever:
    """返回固定检索结果的假检索器。"""

    articles: list[RetrievedArticle]
    name: str
    last_top_k: int | None = None

    def retrieve(self, query: str, top_k: int = 5) -> RetrieverResult:
        self.last_top_k = top_k
        return RetrieverResult(query=query.strip(), top_k=top_k, retrieved_articles=self.articles[:top_k])


def test_hybrid_retriever_merges_dense_and_bm25_candidates_with_deduplication():
    """hybrid 应合并两路候选，并对相同 article_number 去重。"""
    dense = FakeRetriever(
        [_retrieved("第四百六十九条", 469, 0.9, "dense"), _retrieved("第四百九十条", 490, 0.8, "dense")],
        name="dense",
    )
    bm25 = FakeRetriever(
        [_retrieved("第四百六十九条", 469, 3.0, "bm25"), _retrieved("第一百三十五条", 135, 2.0, "bm25")],
        name="bm25",
    )
    retriever = HybridArticleRetriever(dense, bm25, dense_candidate_k=10, bm25_candidate_k=10, rrf_k=60)

    result = retriever.retrieve("口头合同", top_k=3)
    article_numbers = [article.article_number for article in result.retrieved_articles]

    assert article_numbers == ["第四百六十九条", "第四百九十条", "第一百三十五条"]
    assert len(article_numbers) == len(set(article_numbers))
    assert result.retrieved_articles[0].metadata["retrieval_source"] == "hybrid"
    assert set(result.retrieved_articles[0].metadata["retrieval_sources"]) == {"dense", "bm25"}
    assert dense.last_top_k == 10
    assert bm25.last_top_k == 10


def test_reciprocal_rank_fusion_is_stable_for_ties():
    """RRF 分数相同时应按首次进入融合池的顺序稳定排序。"""
    dense = [_retrieved("第一条", 1, 1.0, "dense"), _retrieved("第二条", 2, 0.9, "dense")]
    bm25 = [_retrieved("第三条", 3, 2.0, "bm25"), _retrieved("第四条", 4, 1.0, "bm25")]

    fused = reciprocal_rank_fusion([dense, bm25], rrf_k=60, top_k=4)

    assert [article.article_number for article in fused] == ["第一条", "第三条", "第二条", "第四条"]


def test_hybrid_retriever_respects_top_k():
    """hybrid 输出数量不应超过 top-k。"""
    dense = FakeRetriever([_retrieved("第一条", 1, 1.0, "dense"), _retrieved("第二条", 2, 0.9, "dense")], name="dense")
    bm25 = FakeRetriever([_retrieved("第三条", 3, 1.0, "bm25"), _retrieved("第四条", 4, 0.9, "bm25")], name="bm25")
    retriever = HybridArticleRetriever(dense, bm25)

    result = retriever.retrieve("测试", top_k=2)

    assert len(result.retrieved_articles) == 2


def test_create_retriever_by_mode_supports_dense_bm25_and_hybrid():
    """retrieval mode 工厂应支持 dense、bm25 和 hybrid 三种模式。"""
    dense = FakeRetriever([_retrieved("第一条", 1, 1.0, "dense")], name="dense")
    bm25 = FakeRetriever([_retrieved("第二条", 2, 1.0, "bm25")], name="bm25")

    assert create_retriever_by_mode("dense", dense, bm25) is dense
    assert create_retriever_by_mode("bm25", dense, bm25) is bm25
    hybrid = create_retriever_by_mode("hybrid", dense, bm25)
    assert isinstance(hybrid, HybridArticleRetriever)
    assert hybrid.retrieve("测试", top_k=2).retrieved_articles


def test_create_retriever_by_mode_rejects_unknown_mode():
    """未知 retrieval mode 应清晰失败。"""
    dense = FakeRetriever([], name="dense")
    bm25 = FakeRetriever([], name="bm25")

    with pytest.raises(ValueError, match="未知检索模式"):
        create_retriever_by_mode("rerank", dense, bm25)
