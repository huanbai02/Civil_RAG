"""民法典 RAG 策略对比使用的 evaluation 指标。

本模块根据检索法条和生成回答计算确定性工程指标。它不执行检索、不调用 LLM，
也不在超出评估标签对比范围外判断法律正确性。
"""
from __future__ import annotations

import re
from typing import Iterable, Sequence

from src.rag.prompts import STRUCTURED_REQUIRED_SECTIONS
from src.schemas import RetrievedArticle


ARTICLE_CITATION_PATTERN = re.compile(r"第[一二三四五六七八九十百千万零〇两0-9]+条")
DISCLAIMER_KEYWORDS = ["不构成正式法律意见", "仅供学习", "仅供参考", "不能替代律师", "不替代律师"]


def normalize_article_label(article_label: str) -> str:
    """规范化用于指标比较的法条标签。

    参数：
        article_label: 来自 gold data、检索结果或生成文本的法条标签。

    返回：
        去除法律名称前缀后的法条标签，例如 ``第四百六十九条``。
    """
    return article_label.strip().replace("《中华人民共和国民法典》", "")


def compute_retrieval_metrics(retrieved_articles: Sequence[RetrievedArticle], gold_articles: Sequence[str]) -> dict:
    """计算单个问题的 top-k 检索命中和召回指标。

    参数：
        retrieved_articles: 按相关度排序的检索法条记录。
        gold_articles: evaluation set 标注的 gold article 标签。

    返回：
        Top-1 hit、Top-3 recall 和 Top-5 recall。没有 gold articles 的超出范围问题
        在检索指标上返回 0。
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
    """从生成回答中抽取被引用的民法典法条标签。"""
    citations = ARTICLE_CITATION_PATTERN.findall(answer_text)
    return list(dict.fromkeys(normalize_article_label(citation) for citation in citations))


def compute_citation_metrics(answer_text: str, retrieved_articles: Sequence[RetrievedArticle]) -> dict:
    """计算单个回答的引用准确率和无检索支持引用比例。

    回答引用的法条如果出现在当前检索结果中，则计为 grounded；如果未出现在当前检索上下文中，
    则计入 hallucinated articles。这里的 hallucinated 是工程指标含义，不代表完整法律事实判断。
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
    """返回 Structured RAG 必需栏目在回答中出现的比例。"""
    present_count = sum(1 for section in STRUCTURED_REQUIRED_SECTIONS if section in answer_text)
    return present_count / len(STRUCTURED_REQUIRED_SECTIONS)


def has_disclaimer(answer_text: str) -> float:
    """回答包含可识别免责声明时返回 1.0，否则返回 0.0。"""
    return 1.0 if any(keyword in answer_text for keyword in DISCLAIMER_KEYWORDS) else 0.0


def compute_answer_metrics(answer_text: str, retrieved_articles: Sequence[RetrievedArticle]) -> dict:
    """计算回答级引用、格式完整性和免责声明指标。"""
    citation_metrics = compute_citation_metrics(answer_text, retrieved_articles)
    return {
        **citation_metrics,
        "format_completeness": compute_format_completeness(answer_text),
        "disclaimer_inclusion": has_disclaimer(answer_text),
    }


def average(values: Iterable[float]) -> float:
    """安全计算指标均值；空序列返回 0。"""
    values = list(values)
    if not values:
        return 0.0
    return sum(values) / len(values)
