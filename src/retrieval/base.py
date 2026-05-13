"""检索层共享数据结构。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from src.schemas import RetrievedArticle


@dataclass
class RetrieverResult:
    """一次检索调用返回的结构化结果。"""

    query: str
    top_k: int
    retrieved_articles: List[RetrievedArticle]
