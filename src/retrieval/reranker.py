"""轻量 reranker 接口与实现。

本模块只负责对已有候选法条做二阶段排序，不负责召回候选、不调用生成 LLM，
也不改变主 RAG 流程。当前默认实现是可复现、无外部模型依赖的词面 reranker，
用于 retrieval-only 可行性实验。
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

from src.retrieval.bm25_retriever import tokenize_for_bm25
from src.schemas import RetrievedArticle


@dataclass(frozen=True)
class RerankedArticle:
    """reranker 对单条候选法条的排序结果。"""

    article: RetrievedArticle
    rerank_score: float
    original_rank: int


class RerankerProtocol(Protocol):
    """reranker 实现需要满足的最小接口。"""

    reranker_type: str

    def rerank(self, query: str, articles: Sequence[RetrievedArticle]) -> list[RerankedArticle]:
        """根据 query 对候选法条重排。"""
        ...

class NoOpReranker:
    """保持原始候选顺序的基线 reranker。"""

    reranker_type = "none"

    def rerank(self, query: str, articles: Sequence[RetrievedArticle]) -> list[RerankedArticle]:
        """返回与输入顺序相同的候选列表。"""
        return [RerankedArticle(article=article, rerank_score=0.0, original_rank=index) for index, article in enumerate(articles, start=1)]


class LexicalReranker:
    """基于问题与法条词面重叠的轻量 reranker。

    分数同时考虑 token overlap、归一化覆盖率和原检索分数的极小 tie-breaker。
    该实现不依赖外部模型，适合在无法稳定加载 cross-encoder 时作为 fallback。
    """

    reranker_type = "lexical"

    def rerank(self, query: str, articles: Sequence[RetrievedArticle]) -> list[RerankedArticle]:
        """按词面相关度对候选法条重排，分数相同则保留原始候选顺序。"""
        query_tokens = tokenize_for_bm25(query)
        reranked = [
            RerankedArticle(
                article=article,
                rerank_score=self.score(query_tokens, article),
                original_rank=index,
            )
            for index, article in enumerate(articles, start=1)
        ]
        return sorted(reranked, key=lambda item: (-item.rerank_score, item.original_rank))

    def score(self, query_tokens: Sequence[str], article: RetrievedArticle) -> float:
        """计算问题 token 与候选法条之间的轻量词面相关度。"""
        if not query_tokens:
            return 0.0
        article_text = "\n".join(
            part
            for part in [article.book, article.chapter, article.section, article.article_number, article.article_text]
            if part
        )
        article_tokens = tokenize_for_bm25(article_text)
        if not article_tokens:
            return 0.0

        query_counts = Counter(query_tokens)
        article_counts = Counter(article_tokens)
        overlap_score = 0.0
        matched_unique_terms = 0
        for token, query_count in query_counts.items():
            article_count = article_counts.get(token, 0)
            if article_count <= 0:
                continue
            matched_unique_terms += 1
            # 中文法条文本可能较长，使用 log 缩放避免高频普通字支配排序。
            overlap_score += min(query_count, article_count) * (1.0 + math.log1p(article_count))
        coverage_score = matched_unique_terms / len(set(query_tokens))
        original_score_bonus = min(max(float(article.score), 0.0), 1.0) * 1e-6
        return float(overlap_score + coverage_score + original_score_bonus)


class CrossEncoderReranker:
    """可选 cross-encoder reranker 包装器。

    该类仅在调用方显式传入已加载模型时使用；本模块不会自动下载模型，避免实验阶段
    因网络或模型体积影响 retrieval-only 验证。
    """

    reranker_type = "cross_encoder"

    def __init__(self, model: Any) -> None:
        self.model = model

    def rerank(self, query: str, articles: Sequence[RetrievedArticle]) -> list[RerankedArticle]:
        """使用外部 cross-encoder 模型为候选法条打分并重排。"""
        pairs = [(query, article.article_text) for article in articles]
        raw_scores = self.model.predict(pairs)
        reranked = [
            RerankedArticle(article=article, rerank_score=float(score), original_rank=index)
            for index, (article, score) in enumerate(zip(articles, raw_scores), start=1)
        ]
        return sorted(reranked, key=lambda item: (-item.rerank_score, item.original_rank))
