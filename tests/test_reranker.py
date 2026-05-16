"""测试轻量 reranker 的排序行为。"""
from __future__ import annotations

from src.retrieval.reranker import LexicalReranker, NoOpReranker, RerankedArticle
from src.schemas import RetrievedArticle


def _article(number: str, number_int: int, text: str, score: float = 1.0) -> RetrievedArticle:
    """构造 reranker 单元测试使用的法条。"""
    return RetrievedArticle(
        article_id=f"article_{number_int:04d}",
        article_number=number,
        article_number_int=number_int,
        article_text=text,
        score=score,
        metadata={"retrieval_source": "hybrid"},
    )


def test_noop_reranker_keeps_original_order_and_scores():
    """NoOpReranker 不应改变候选法条顺序。"""
    articles = [
        _article("第一条", 1, "合同成立"),
        _article("第二条", 2, "租赁期限"),
    ]

    reranked = NoOpReranker().rerank("租赁合同", articles)

    assert [item.article.article_number for item in reranked] == ["第一条", "第二条"]
    assert [item.rerank_score for item in reranked] == [0.0, 0.0]


def test_lexical_reranker_promotes_keyword_matched_article():
    """LexicalReranker 应把与问题关键词更匹配的法条排到前面。"""
    articles = [
        _article("第一条", 1, "买卖合同的标的物交付规则"),
        _article("第二条", 2, "租赁合同的租金支付和租赁期限规则"),
    ]

    reranked = LexicalReranker().rerank("租赁合同租金怎么算？", articles)

    assert [item.article.article_number for item in reranked] == ["第二条", "第一条"]
    assert reranked[0].rerank_score > reranked[1].rerank_score


def test_lexical_reranker_sort_is_stable_when_scores_tie():
    """reranker 分数相同时应保持原始候选顺序，避免无意义抖动。"""
    articles = [
        _article("第一条", 1, "无关文本"),
        _article("第二条", 2, "同样无关文本"),
    ]

    reranked = LexicalReranker().rerank("保证责任", articles)

    assert [item.article.article_number for item in reranked] == ["第一条", "第二条"]


def test_reranked_article_preserves_article_and_score():
    """RerankedArticle 应显式保存原始法条和 reranker 分数。"""
    article = _article("第一条", 1, "测试文本")

    item = RerankedArticle(article=article, rerank_score=1.5, original_rank=3)

    assert item.article is article
    assert item.rerank_score == 1.5
    assert item.original_rank == 3
