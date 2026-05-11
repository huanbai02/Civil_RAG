"""民法典法条引用的确定性校验工具。

本模块只负责从模型回答中抽取法条编号，并用已解析的民法典法条库和本次检索上下文
做规则校验。本模块不调用 LLM，不判断回答内容的法律正确性，也不修改模型回答。
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Sequence

from src.schemas import RetrievedArticle

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTICLES_PATH = ROOT / "data" / "processed" / "civil_code_articles.json"
ARTICLE_CITATION_PATTERN = re.compile(r"第[一二三四五六七八九十百千万零〇两0-9]+条")


def normalize_article_label(article_label: str) -> str:
    """规范化模型回答、检索结果或数据文件中的法条编号。

    当前项目统一使用类似 ``第四百六十九条`` 的法条标签。模型有时会在前面加上
    ``《中华人民共和国民法典》``，这里仅移除法律名称和首尾空白，不做语义转换。
    """
    return article_label.strip().replace("《中华人民共和国民法典》", "")


def extract_cited_articles(answer_text: str) -> list[str]:
    """从回答文本中抽取法条编号，并按首次出现顺序去重。"""
    citations = ARTICLE_CITATION_PATTERN.findall(answer_text or "")
    return list(dict.fromkeys(normalize_article_label(citation) for citation in citations))


@lru_cache(maxsize=4)
def load_valid_article_numbers(articles_path: str | Path = DEFAULT_ARTICLES_PATH) -> frozenset[str]:
    """加载民法典法条编号集合，用于判断引用是否真实存在。

    Args:
        articles_path: 预处理后的 ``civil_code_articles.json`` 路径。

    Returns:
        规范化后的法条编号集合。

    Raises:
        FileNotFoundError: 法条数据文件不存在。
        json.JSONDecodeError: 法条数据文件不是合法 JSON。
    """
    path = Path(articles_path)
    records = json.loads(path.read_text(encoding="utf-8"))
    return frozenset(
        normalize_article_label(str(record.get("article_number", "")))
        for record in records
        if record.get("article_number")
    )


def verify_citations(
    answer_text: str,
    retrieved_articles: Sequence[RetrievedArticle],
    strategy: str,
    articles_path: str | Path = DEFAULT_ARTICLES_PATH,
) -> dict:
    """校验回答中的民法典法条引用。

    Args:
        answer_text: 模型生成的原始回答文本。
        retrieved_articles: 本次 RAG 检索得到并传入模型上下文的法条。
        strategy: 当前策略名称。``prompt_only`` 没有检索上下文，因此不计算 unsupported。
        articles_path: 民法典预处理法条文件路径，测试可传入临时数据文件。

    Returns:
        稳定结构的引用校验结果字典，包含 cited/supported/unsupported/invalid 四类列表。
    """
    cited_articles = extract_cited_articles(answer_text)
    valid_article_numbers = load_valid_article_numbers(str(articles_path))
    retrieved_labels = {normalize_article_label(article.article_number) for article in retrieved_articles}

    invalid_citations = [article for article in cited_articles if article not in valid_article_numbers]
    valid_citations = [article for article in cited_articles if article in valid_article_numbers]

    if strategy == "prompt_only":
        supported_citations: list[str] = []
        unsupported_citations: list[str] = []
    else:
        supported_citations = [article for article in valid_citations if article in retrieved_labels]
        unsupported_citations = [article for article in valid_citations if article not in retrieved_labels]

    return {
        "cited_articles": cited_articles,
        "supported_citations": supported_citations,
        "unsupported_citations": unsupported_citations,
        "invalid_citations": invalid_citations,
        "citation_count": len(cited_articles),
        "supported_citation_count": len(supported_citations),
        "unsupported_citation_count": len(unsupported_citations),
        "invalid_citation_count": len(invalid_citations),
        "prompt_only_mode": strategy == "prompt_only",
    }
