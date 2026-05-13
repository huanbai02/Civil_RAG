"""Dense + BM25 hybrid retrieval。

本模块负责组合已有 dense retriever 和 BM25 retriever，使用 Reciprocal Rank Fusion
生成稳定、可复现的融合排序。模块不修改底层检索器，也不生成模型回答。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from src.retrieval.base import RetrieverResult
from src.schemas import RetrievedArticle


class RetrieverLike(Protocol):
    """Hybrid 检索所需的最小检索器接口。"""

    def retrieve(self, query: str, top_k: int = 5) -> RetrieverResult:
        """返回统一 RetrieverResult。"""


@dataclass
class HybridArticleRetriever:
    """使用 RRF 融合 dense 和 BM25 候选的检索器。"""

    dense_retriever: RetrieverLike
    bm25_retriever: RetrieverLike
    dense_candidate_k: int = 20
    bm25_candidate_k: int = 20
    rrf_k: int = 60

    def retrieve(self, query: str, top_k: int = 5) -> RetrieverResult:
        """检索 dense 和 BM25 候选，并返回融合后的 top-k 法条。"""
        normalized_query = query.strip()
        if not normalized_query:
            raise ValueError("检索问题不能为空。")
        if top_k <= 0:
            raise ValueError("top_k 必须是正整数。")
        dense_result = self.dense_retriever.retrieve(normalized_query, top_k=max(top_k, self.dense_candidate_k))
        bm25_result = self.bm25_retriever.retrieve(normalized_query, top_k=max(top_k, self.bm25_candidate_k))
        fused_articles = reciprocal_rank_fusion(
            [dense_result.retrieved_articles, bm25_result.retrieved_articles],
            rrf_k=self.rrf_k,
            top_k=top_k,
        )
        return RetrieverResult(query=normalized_query, top_k=top_k, retrieved_articles=fused_articles)


def reciprocal_rank_fusion(article_lists: Sequence[Sequence[RetrievedArticle]], rrf_k: int = 60, top_k: int = 5) -> list[RetrievedArticle]:
    """对多路候选执行 Reciprocal Rank Fusion。

    相同 article_number 会合并分数和来源；排序按 RRF 分数降序，分数相同则按首次进入融合池的顺序。
    """
    fused: dict[str, dict] = {}
    first_seen_order = 0
    for articles in article_lists:
        for rank, article in enumerate(articles, start=1):
            key = article.article_number
            contribution = 1.0 / (rrf_k + rank)
            source = article.metadata.get("retrieval_source") or "dense"
            if key not in fused:
                metadata = dict(article.metadata)
                metadata["retrieval_source"] = "hybrid"
                metadata["retrieval_sources"] = [source]
                fused[key] = {
                    "article": article.model_copy(update={"score": 0.0, "metadata": metadata}),
                    "score": 0.0,
                    "order": first_seen_order,
                }
                first_seen_order += 1
            fused[key]["score"] += contribution
            sources = fused[key]["article"].metadata.setdefault("retrieval_sources", [])
            if source not in sources:
                sources.append(source)
    ranked_items = sorted(fused.values(), key=lambda item: (-item["score"], item["order"]))
    results: list[RetrievedArticle] = []
    for item in ranked_items[:top_k]:
        article = item["article"]
        results.append(article.model_copy(update={"score": float(item["score"])}))
    return results


def create_retriever_by_mode(
    retrieval_mode: str,
    dense_retriever: RetrieverLike,
    bm25_retriever: RetrieverLike,
    dense_candidate_k: int = 20,
    bm25_candidate_k: int = 20,
    rrf_k: int = 60,
) -> RetrieverLike:
    """根据 retrieval_mode 返回 dense、BM25 或 hybrid 检索器。"""
    mode = retrieval_mode.strip().lower()
    if mode == "dense":
        return dense_retriever
    if mode == "bm25":
        return bm25_retriever
    if mode == "hybrid":
        return HybridArticleRetriever(
            dense_retriever=dense_retriever,
            bm25_retriever=bm25_retriever,
            dense_candidate_k=dense_candidate_k,
            bm25_candidate_k=bm25_candidate_k,
            rrf_k=rrf_k,
        )
    raise ValueError(f"未知检索模式：{retrieval_mode}")
