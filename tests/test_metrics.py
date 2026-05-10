"""Tests for evaluation metrics used in batch strategy comparison."""

from src.evaluation.metrics import (
    compute_format_completeness,
    compute_retrieval_metrics,
    detect_cited_articles,
    has_disclaimer,
)
from src.schemas import RetrievedArticle


def _article(number: str, number_int: int) -> RetrievedArticle:
    """Create a minimal retrieved article for metric tests."""
    return RetrievedArticle(
        article_id=f"article_{number_int:04d}",
        article_number=number,
        article_number_int=number_int,
        article_text="测试法条正文",
        score=1.0,
    )


def test_retrieval_metrics_compute_top_hit_and_recall():
    """Retrieval metrics should compare ranked retrieved articles with gold labels."""
    retrieved = [_article("第四百六十九条", 469), _article("第四百九十条", 490)]

    metrics = compute_retrieval_metrics(retrieved, gold_articles=["第四百六十九条", "第一百三十五条"])

    assert metrics["top1_article_hit"] == 1.0
    assert metrics["top3_article_recall"] == 0.5
    assert metrics["top5_article_recall"] == 0.5


def test_citation_detection_and_hallucination_rate():
    """Citation metrics should detect cited and hallucinated article numbers."""
    answer_text = "依据第四百六十九条和第九百九十九条，可以初步解释。"
    cited = detect_cited_articles(answer_text)

    assert cited == ["第四百六十九条", "第九百九十九条"]


def test_format_completeness_and_disclaimer_detection():
    """Structured answers should be checked for required sections and disclaimer."""
    answer_text = "【相关民法典条文】x\n【通俗解释】x\n【适用边界】x\n【免责声明】本回答仅供学习参考，不构成正式法律意见。"

    assert compute_format_completeness(answer_text) == 1.0
    assert has_disclaimer(answer_text) == 1.0
