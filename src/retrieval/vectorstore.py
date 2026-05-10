"""FAISS vector store utilities for Civil Code article retrieval.

This retrieval-layer module is responsible for building, saving, loading, and
querying a FAISS index over article-level Civil Code records. It deliberately
returns typed article evidence only; it does not generate legal explanations,
construct prompts, or make legal judgments.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import faiss
import numpy as np

from src.schemas import CivilCodeArticle, RetrievedArticle
from src.utils.io import ensure_parent_dir, read_json, write_json

from .embedding_model import EmbeddingModel


CHINESE_QUERY_STOP_CHARS = set("？，。！？的了吗呢啊我你他她它们和与及或在是有需要可以")


QUERY_EXPANSION_RULES = [
    {
        "triggers": ("口头", "合同"),
        "expansion": "当事人订立合同 可以采用书面形式 口头形式 或者其他形式",
        "phrases": ("口头形式", "订立合同"),
    },
    {
        "triggers": ("狗",),
        "expansion": "饲养动物造成他人损害 动物饲养人或者管理人承担侵权责任",
        "phrases": ("饲养动物", "造成他人损害", "动物饲养人"),
    },
    {
        "triggers": ("照片",),
        "expansion": "肖像权 未经肖像权人同意 制作 使用 公开 肖像",
        "phrases": ("肖像", "肖像权", "未经肖像权人同意"),
    },
    {
        "triggers": ("肖像",),
        "expansion": "肖像权 未经肖像权人同意 制作 使用 公开 肖像",
        "phrases": ("肖像", "肖像权", "未经肖像权人同意"),
    },
    {
        "triggers": ("遗嘱",),
        "expansion": "继承 遗产 法定继承 遗嘱继承",
        "phrases": ("遗产", "继承", "遗嘱"),
    },
    {
        "triggers": ("遗产",),
        "expansion": "继承 遗产 法定继承 遗嘱继承",
        "phrases": ("遗产", "继承"),
    },
    {
        "triggers": ("租房",),
        "expansion": "租赁合同 出租人 承租人 解除合同",
        "phrases": ("租赁合同", "出租人", "承租人"),
    },
    {
        "triggers": ("房东",),
        "expansion": "租赁合同 出租人 承租人 解除合同",
        "phrases": ("租赁合同", "出租人", "承租人"),
    },
]


def format_article_for_embedding(article: CivilCodeArticle) -> str:
    """Format one article and its hierarchy metadata for vector indexing.

    Args:
        article: A validated Civil Code article record.

    Returns:
        A newline-separated string containing law name, hierarchy labels, article
        number, and article text.

    Notes:
        The vector store remains article-level. Adding hierarchy labels only
        improves semantic matching; it does not merge multiple articles into one
        chunk or add non-source content to the article record itself.
    """
    article_parts = [
        article.law_name,
        article.book or "",
        article.chapter or "",
        article.section or "",
        article.article_number,
        article.article_text,
    ]
    return "\n".join(part for part in article_parts if part)


def expand_query_for_embedding(query: str) -> str:
    """Expand short everyday questions with transparent retrieval-only keywords.

    Args:
        query: The original user question.

    Returns:
        The original query plus conservative Civil-Code terminology when a known
        everyday wording is detected.

    Notes:
        This function only affects retrieval. It must not be used as generated
        legal advice, and it must not introduce facts that are absent from the
        Civil Code article text. The expansion rules are intentionally small and
        explicit so they can be inspected in evaluation.
    """
    expanded_parts = [query]
    for rule in QUERY_EXPANSION_RULES:
        if all(trigger in query for trigger in rule["triggers"]):
            expanded_parts.append(rule["expansion"])
    return "\n".join(dict.fromkeys(expanded_parts))


def lexical_relevance_score(query: str, document: str) -> float:
    """Compute a bounded lexical reranking boost for one candidate article.

    Args:
        query: The original user question before retrieval expansion.
        document: The formatted article text used for matching.

    Returns:
        A small non-negative score. The score is capped so the dense vector score
        remains the main ranking signal.

    Notes:
        Chinese legal queries often contain short exact terms such as "口头",
        "肖像", or "遗嘱". Dense embeddings can underweight these terms, so this
        deterministic boost improves grounding while remaining explainable.
    """
    query_chars = {
        character
        for character in query
        if character.strip() and character not in CHINESE_QUERY_STOP_CHARS
    }
    if not query_chars:
        return 0.0

    character_overlap = sum(1 for character in query_chars if character in document)
    phrase_boost = sum(0.08 for phrase in query_phrases(query) if phrase in document)
    return min(0.45, 0.04 * character_overlap + phrase_boost)


def query_phrases(query: str) -> list[str]:
    """Return exact legal phrases that should be boosted for a query.

    The phrase list is derived from the same transparent rule table as query
    expansion. It is private to retrieval ranking and should not be displayed as
    model-generated legal reasoning.
    """
    phrases: list[str] = []
    for rule in QUERY_EXPANSION_RULES:
        if all(trigger in query for trigger in rule["triggers"]):
            phrases.extend(rule["phrases"])
    return list(dict.fromkeys(phrases))


@dataclass
class VectorStoreConfig:
    """File paths needed to persist and reload a FAISS article vector store."""

    index_path: Path
    articles_path: Path
    metadata_path: Path


@dataclass
class FaissVectorStore:
    """In-memory FAISS index paired with ordered Civil Code article records."""

    index: faiss.Index
    articles: List[CivilCodeArticle]
    embeddings: np.ndarray

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> tuple[np.ndarray, np.ndarray]:
        """Run raw FAISS search for a single query vector.

        Args:
            query_vector: A one-dimensional embedding vector or a one-row matrix.
            top_k: Number of nearest neighbors to request from FAISS.

        Returns:
            A tuple of ``(scores, indices)`` arrays returned by FAISS.
        """
        normalized_query_vector = np.asarray(query_vector, dtype="float32")
        if normalized_query_vector.ndim == 1:
            normalized_query_vector = normalized_query_vector[None, :]
        distances, indices = self.index.search(normalized_query_vector, top_k)
        return distances, indices


@dataclass
class SearchResult:
    """Internal retrieval result before conversion to the public schema."""

    article: CivilCodeArticle
    score: float

    def to_retrieved_article(self) -> RetrievedArticle:
        """Convert this internal result into the stable cross-module schema."""
        return RetrievedArticle(
            article_id=self.article.article_id,
            article_number=self.article.article_number,
            article_number_int=self.article.article_number_int,
            article_text=self.article.article_text,
            book=self.article.book,
            chapter=self.article.chapter,
            section=self.article.section,
            score=self.score,
            metadata=self.article.metadata,
        )


class FaissVectorStoreManager:
    """Build, persist, load, and query a FAISS-backed article vector store."""

    def __init__(self, config: VectorStoreConfig, embedding_model: EmbeddingModel) -> None:
        """Create a manager around persisted paths and an embedding backend.

        Args:
            config: Paths for index, stored articles, and vector-store metadata.
            embedding_model: Object that converts text into dense vectors.
        """
        self.config = config
        self.embedding_model = embedding_model

    def build(self, articles: Sequence[CivilCodeArticle]) -> FaissVectorStore:
        """Build an inner-product FAISS index from Civil Code articles.

        Args:
            articles: Ordered article records to index.

        Returns:
            A vector store containing the FAISS index and original article order.

        Raises:
            ValueError: If the article list is empty or the embedding model
                returns an empty embedding matrix.
        """
        article_texts_for_indexing = [format_article_for_embedding(article) for article in articles]
        embeddings = self.embedding_model.encode(article_texts_for_indexing)
        if embeddings.size == 0:
            raise ValueError("Cannot build a vector store from an empty article list.")

        embedding_dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(embedding_dimension)
        index.add(np.asarray(embeddings, dtype="float32"))
        return FaissVectorStore(index=index, articles=list(articles), embeddings=embeddings)

    def save(self, store: FaissVectorStore) -> None:
        """Persist the FAISS index and article records to disk.

        Side effects:
            Writes three files: the FAISS binary index, the validated article JSON
            used by the index, and a small metadata JSON file.
        """
        ensure_parent_dir(self.config.index_path)
        ensure_parent_dir(self.config.articles_path)
        ensure_parent_dir(self.config.metadata_path)
        faiss.write_index(store.index, str(self.config.index_path))
        write_json(self.config.articles_path, [article.model_dump(mode="json") for article in store.articles])
        write_json(
            self.config.metadata_path,
            {
                "dimension": int(store.embeddings.shape[1]),
                "article_count": len(store.articles),
                "index_type": "IndexFlatIP",
            },
        )

    def load(self) -> FaissVectorStore:
        """Load a previously saved FAISS vector store from disk.

        Returns:
            A vector store with a live FAISS index and validated article records.

        Raises:
            Any file or JSON parsing errors from missing/corrupt persisted files
            are allowed to surface, because retrieval cannot run safely without a
            complete index and matching article metadata.
        """
        index = faiss.read_index(str(self.config.index_path))
        articles_data = read_json(self.config.articles_path)
        articles = [CivilCodeArticle.model_validate(item) for item in articles_data]
        placeholder_embeddings = np.empty((len(articles), index.d), dtype="float32")
        return FaissVectorStore(index=index, articles=articles, embeddings=placeholder_embeddings)

    def search(self, store: FaissVectorStore, query: str, top_k: int = 5) -> List[SearchResult]:
        """Search articles and rerank FAISS candidates with lexical evidence.

        Args:
            store: Loaded vector store.
            query: Original user question.
            top_k: Number of final article results to return.

        Returns:
            Search results sorted by combined dense and lexical score.

        Notes:
            FAISS supplies the main semantic signal. The lexical reranker is a
            bounded, deterministic boost for exact legal terms so retrieval stays
            grounded and explainable for evaluation.
        """
        expanded_query = expand_query_for_embedding(query)
        query_vector = self.embedding_model.encode([expanded_query])[0]
        candidate_count = min(len(store.articles), max(top_k * 20, 50))
        distances, indices = store.search(query_vector, top_k=candidate_count)

        reranked_results: List[SearchResult] = []
        for semantic_score, article_index in zip(distances[0], indices[0]):
            if article_index < 0 or article_index >= len(store.articles):
                continue
            article = store.articles[int(article_index)]
            formatted_article = format_article_for_embedding(article)
            lexical_score = lexical_relevance_score(query, formatted_article)
            combined_score = float(semantic_score) + lexical_score
            reranked_results.append(SearchResult(article=article, score=combined_score))

        reranked_results.sort(key=lambda item: item.score, reverse=True)
        return reranked_results[:top_k]
