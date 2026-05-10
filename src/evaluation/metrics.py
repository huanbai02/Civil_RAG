"""Evaluation metrics for Civil Code RAG strategy comparison.

This module computes deterministic metrics from retrieved articles and generated
answers. It does not run retrieval, call LLM APIs, or decide legal correctness
beyond comparing outputs with the evaluation set labels.
"""
from __future__ import annotations

import re
from typing import Iterable, Sequence

from src.rag.prompts import STRUCTURED_REQUIRED_SECTIONS
from src.schemas import RetrievedArticle


ARTICLE_CITATION_PATTERN = re.compile(r"第[一二三四五六七八九十百千万零〇两0-9]+条")
DISCLAIMER_KEYWORDS = ["不构成正式法律意见", "仅供学习", "仅供参考", "不能替代律师", "不替代律师"]


def normalize_article_label(article_label: str) -> str:
    """Normalize article labels for metric comparison.

    Args:
        article_label: Article label from gold data, retrieval, or generated text.

    Returns:
        A stripped label such as ``第四百六十九条``.
    """
    return article_label.strip().replace("《中华人民共和国民法典》", "")


def compute_retrieval_metrics(retrieved_articles: Sequence[RetrievedArticle], gold_articles: Sequence[str]) -> dict:
    """Compute top-k retrieval hit and recall metrics for one question.

    Args:
        retrieved_articles: Ranked retrieved article records.
        gold_articles: Gold article labels from the evaluation set.

    Returns:
        Metrics for Top-1 hit, Top-3 recall, and Top-5 recall. Out-of-scope
        questions with no gold articles return zeros for retrieval metrics.
    """
    normalized_gold = {normalize_article_label(article) for article in gold_articles if article}
    retrieved_labels = [normalize_article_label(article.article_number) for article in retrieved_articles]
    if not normalized_gold:
        return {"top1_article_hit": 0.0, "top3_article_recall": 0.0, "top5_article_recall": 0.0}

    top1_hit = 1.0 if retrieved_labels and retrieved_labels[0] in normalized_gold else 0.0
    top3_recall = len(normalized_gold.intersection(retrieved_labels[:3])) / len(normalized_gold)
    top5_recall = len(normalized_gold.intersection(retrieved_labels[:5])) / len(normalized_gold)
    return {
        "top1_article_hit": top1_hit,
        "top3_article_recall": top3_recall,
        "top5_article_recall": top5_recall,
    }


def detect_cited_articles(answer_text: str) -> list[str]:
    """Extract Civil Code article labels cited in generated answer text."""
    citations = ARTICLE_CITATION_PATTERN.findall(answer_text)
    return list(dict.fromkeys(normalize_article_label(citation) for citation in citations))


def compute_citation_metrics(answer_text: str, retrieved_articles: Sequence[RetrievedArticle]) -> dict:
    """Compute citation accuracy and hallucination rate for one answer.

    A cited article is counted as grounded when it appears in the retrieved
    article list. Citations not present in retrieved context are treated as
    hallucinated citations for this engineering metric.
    """
    cited_articles = detect_cited_articles(answer_text)
    retrieved_labels = {normalize_article_label(article.article_number) for article in retrieved_articles}
    if not cited_articles:
        return {
            "cited_article_accuracy": 0.0,
            "hallucinated_article_rate": 0.0,
            "cited_articles": [],
            "hallucinated_articles": [],
        }

    grounded = [article for article in cited_articles if article in retrieved_labels]
    hallucinated = [article for article in cited_articles if article not in retrieved_labels]
    return {
        "cited_article_accuracy": len(grounded) / len(cited_articles),
        "hallucinated_article_rate": len(hallucinated) / len(cited_articles),
        "cited_articles": cited_articles,
        "hallucinated_articles": hallucinated,
    }


def compute_format_completeness(answer_text: str) -> float:
    """Return the fraction of required Structured RAG sections present."""
    present_count = sum(1 for section in STRUCTURED_REQUIRED_SECTIONS if section in answer_text)
    return present_count / len(STRUCTURED_REQUIRED_SECTIONS)


def has_disclaimer(answer_text: str) -> float:
    """Return 1.0 when answer text contains a recognizable disclaimer."""
    return 1.0 if any(keyword in answer_text for keyword in DISCLAIMER_KEYWORDS) else 0.0


def compute_answer_metrics(answer_text: str, retrieved_articles: Sequence[RetrievedArticle]) -> dict:
    """Compute answer-level citation, format, disclaimer, and safety metrics."""
    citation_metrics = compute_citation_metrics(answer_text, retrieved_articles)
    return {
        **citation_metrics,
        "format_completeness": compute_format_completeness(answer_text),
        "disclaimer_inclusion": has_disclaimer(answer_text),
    }


def average(values: Iterable[float]) -> float:
    """Compute a safe arithmetic mean for metric aggregation."""
    values = list(values)
    if not values:
        return 0.0
    return sum(values) / len(values)
