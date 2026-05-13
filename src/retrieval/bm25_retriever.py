"""轻量 BM25 民法典法条检索器。

本模块基于已解析的民法典法条 JSON 构建词面检索器。第一版使用标准库实现 BM25，
不引入中文分词或 rank-bm25 等额外依赖。模块只返回法条证据，不生成回答。
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from src.config import get_settings
from src.retrieval.base import RetrieverResult
from src.schemas import CivilCodeArticle, RetrievedArticle
from src.utils.io import read_json

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+|第[一二三四五六七八九十百千万零〇两0-9]+条|[\u4e00-\u9fff]+")
STOP_CHARS = set("的了吗呢啊和与及或在是有可以需要是否怎么如何什么一个这个那个我们你们他们她们它们")


def tokenize_for_bm25(text: str) -> list[str]:
    """将中文法律文本切分为轻量 BM25 token。

    规则保留英文/数字片段、完整法条编号，以及中文 1-2 gram。该实现可复现、无外部依赖，
    适合作为第一版 lexical retrieval 基线。
    """
    tokens: list[str] = []
    for match in TOKEN_PATTERN.findall(text.lower()):
        if re.fullmatch(r"[a-z0-9]+", match) or re.fullmatch(r"第[一二三四五六七八九十百千万零〇两0-9]+条", match):
            tokens.append(match)
            continue
        chars = [char for char in match if char.strip() and char not in STOP_CHARS]
        tokens.extend(chars)
        tokens.extend("".join(chars[index:index + 2]) for index in range(len(chars) - 1))
    return list(dict.fromkeys(token for token in tokens if token))


def format_article_for_bm25(article: CivilCodeArticle) -> str:
    """将法条层级和正文拼接为 BM25 文档。"""
    return "\n".join(
        part
        for part in [article.law_name, article.book, article.chapter, article.section, article.article_number, article.article_text]
        if part
    )


@dataclass
class BM25ArticleRetriever:
    """基于 BM25 的民法典法条检索器。"""

    articles: Sequence[CivilCodeArticle]
    k1: float = 1.5
    b: float = 0.75

    def __post_init__(self) -> None:
        """预计算文档 token、词频、文档频率和平均长度。"""
        deduplicated_articles: dict[str, CivilCodeArticle] = {}
        for article in self.articles:
            deduplicated_articles.setdefault(article.article_number, article)
        self.articles = list(deduplicated_articles.values())
        self.document_tokens = [tokenize_for_bm25(format_article_for_bm25(article)) for article in self.articles]
        self.term_frequencies = [Counter(tokens) for tokens in self.document_tokens]
        self.document_lengths = [len(tokens) for tokens in self.document_tokens]
        self.average_document_length = sum(self.document_lengths) / len(self.document_lengths) if self.document_lengths else 0.0
        document_frequency: Counter[str] = Counter()
        for tokens in self.document_tokens:
            document_frequency.update(set(tokens))
        self.idf = {
            term: math.log(1 + (len(self.articles) - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def retrieve(self, query: str, top_k: int = 5) -> RetrieverResult:
        """根据 query 返回 top-k BM25 法条结果。"""
        normalized_query = query.strip()
        if not normalized_query:
            raise ValueError("检索问题不能为空。")
        if top_k <= 0:
            raise ValueError("top_k 必须是正整数。")

        query_tokens = tokenize_for_bm25(normalized_query)
        scored_articles: list[tuple[int, float]] = []
        for index, term_frequency in enumerate(self.term_frequencies):
            score = self._score_document(query_tokens, term_frequency, self.document_lengths[index])
            if score > 0:
                scored_articles.append((index, score))
        scored_articles.sort(key=lambda item: (-item[1], self.articles[item[0]].article_number_int))
        retrieved_articles = [
            self._to_retrieved_article(self.articles[index], score)
            for index, score in scored_articles[:top_k]
        ]
        return RetrieverResult(query=normalized_query, top_k=top_k, retrieved_articles=retrieved_articles)

    def _score_document(self, query_tokens: Sequence[str], term_frequency: Counter[str], document_length: int) -> float:
        """计算单篇文档的 BM25 分数。"""
        if not query_tokens or not self.average_document_length:
            return 0.0
        score = 0.0
        for token in query_tokens:
            frequency = term_frequency.get(token, 0)
            if frequency <= 0:
                continue
            denominator = frequency + self.k1 * (1 - self.b + self.b * document_length / self.average_document_length)
            score += self.idf.get(token, 0.0) * frequency * (self.k1 + 1) / denominator
        return float(score)

    def _to_retrieved_article(self, article: CivilCodeArticle, score: float) -> RetrievedArticle:
        """转换为项目统一 RetrievedArticle schema。"""
        metadata = dict(article.metadata)
        metadata["retrieval_source"] = "bm25"
        return RetrievedArticle(
            article_id=article.article_id,
            article_number=article.article_number,
            article_number_int=article.article_number_int,
            article_text=article.article_text,
            book=article.book,
            chapter=article.chapter,
            section=article.section,
            score=score,
            metadata=metadata,
        )


def load_bm25_retriever(articles_path: Path | None = None) -> BM25ArticleRetriever:
    """从持久化法条 JSON 加载 BM25 检索器。"""
    settings = get_settings()
    resolved_articles_path = articles_path or settings.resolve_path(f"{settings.paths.vectorstore_dir}/civil_code_articles.json")
    records = read_json(resolved_articles_path)
    articles = [CivilCodeArticle.model_validate(record) for record in records]
    return BM25ArticleRetriever(articles)
