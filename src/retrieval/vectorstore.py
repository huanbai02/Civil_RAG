"""民法典法条检索使用的 FAISS 向量库工具。

本检索层模块负责构建、保存、加载和查询法条级 FAISS index。模块只返回类型明确的
法条证据，不生成法律解释、不构建 prompt，也不做法律判断。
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
    """将单条法条及其层级信息格式化为向量索引文本。

    参数：
        article: 已校验的民法典法条记录。

    返回：
        包含法律名称、编章节、法条编号和正文的换行分隔文本。

    说明：
        向量库仍保持法条级粒度。加入层级标签只是为了改善语义匹配，
        不会把多条法条合并成一个 chunk，也不会向法条记录写入非来源内容。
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
    """为短日常问题追加透明的检索专用关键词。

    参数：
        query: 原始用户问题。

    返回：
        原始问题，以及在命中已知日常表述时追加的保守民法典术语。

    说明：
        本函数只影响检索，不应被当作生成式法律建议。扩展词不得引入民法典法条文本
        中不存在的事实。规则刻意保持少量、显式，便于在 evaluation 中检查。
    """
    expanded_parts = [query]
    for rule in QUERY_EXPANSION_RULES:
        if all(trigger in query for trigger in rule["triggers"]):
            expanded_parts.append(rule["expansion"])
    return "\n".join(dict.fromkeys(expanded_parts))


def lexical_relevance_score(query: str, document: str) -> float:
    """计算候选法条的有界词面重排加分。

    参数：
        query: 检索扩展前的原始用户问题。
        document: 用于匹配的格式化法条文本。

    返回：
        非负小分数。分数有上限，保证 dense vector 分数仍是主要排序信号。

    说明：
        中文法律问题常包含“口头”“肖像”“遗嘱”等短精确词。Dense embedding 可能低估
        这些词，因此使用确定性加分改善 grounding，同时保持可解释性。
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
    """返回当前问题中应被加权的精确法律短语。

    短语列表来自与 query expansion 相同的透明规则表。它只服务于检索排序，
    不应展示为模型生成的法律推理。
    """
    phrases: list[str] = []
    for rule in QUERY_EXPANSION_RULES:
        if all(trigger in query for trigger in rule["triggers"]):
            phrases.extend(rule["phrases"])
    return list(dict.fromkeys(phrases))


@dataclass
class VectorStoreConfig:
    """持久化和重新加载 FAISS 法条向量库所需的文件路径。"""

    index_path: Path
    articles_path: Path
    metadata_path: Path


@dataclass
class FaissVectorStore:
    """内存中的 FAISS index，以及与 index 行顺序一致的民法典法条记录。"""

    index: faiss.Index
    articles: List[CivilCodeArticle]
    embeddings: np.ndarray

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> tuple[np.ndarray, np.ndarray]:
        """对单个 query vector 执行原始 FAISS 搜索。

        参数：
            query_vector: 一维 embedding 向量或单行矩阵。
            top_k: 向 FAISS 请求的近邻数量。

        返回：
            FAISS 返回的 ``(scores, indices)`` 数组。
        """
        normalized_query_vector = np.asarray(query_vector, dtype="float32")
        if normalized_query_vector.ndim == 1:
            normalized_query_vector = normalized_query_vector[None, :]
        distances, indices = self.index.search(normalized_query_vector, top_k)
        return distances, indices


@dataclass
class SearchResult:
    """转换为公共 schema 之前的内部检索结果。"""

    article: CivilCodeArticle
    score: float

    def to_retrieved_article(self) -> RetrievedArticle:
        """将内部检索结果转换为跨模块稳定使用的检索结果 schema。"""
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
    """构建、持久化、加载和查询 FAISS 法条向量库。"""

    def __init__(self, config: VectorStoreConfig, embedding_model: EmbeddingModel) -> None:
        """创建向量库管理器。

        参数：
            config: index、法条 JSON 和元数据文件路径。
            embedding_model: 将文本转换为 dense vector 的组件。
        """
        self.config = config
        self.embedding_model = embedding_model

    def build(self, articles: Sequence[CivilCodeArticle]) -> FaissVectorStore:
        """根据民法典法条构建内积 FAISS index。

        参数：
            articles: 待索引的有序法条记录。

        返回：
            包含 FAISS index 和原始法条顺序的向量库对象。

        异常：
            ValueError: 法条列表为空，或 embedding 模型返回空矩阵。
        """
        article_texts_for_indexing = [format_article_for_embedding(article) for article in articles]
        embeddings = self.embedding_model.encode(article_texts_for_indexing)
        if embeddings.size == 0:
            raise ValueError("不能使用空法条列表构建向量库。")

        embedding_dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(embedding_dimension)
        index.add(np.asarray(embeddings, dtype="float32"))
        return FaissVectorStore(index=index, articles=list(articles), embeddings=embeddings)

    def save(self, store: FaissVectorStore) -> None:
        """将 FAISS index 和法条记录持久化到磁盘。

        副作用：
            写入三个文件：FAISS 二进制 index、与 index 行对齐的法条 JSON、
            以及小型元数据 JSON。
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
        """从磁盘加载已保存的 FAISS 向量库。

        返回：
            包含可用 FAISS index 和已校验法条记录的向量库对象。

        异常：
            缺失或损坏文件导致的文件/JSON 解析错误会直接抛出，因为没有完整且匹配的
            index 与法条元数据时，检索不能安全运行。
        """
        index = faiss.read_index(str(self.config.index_path))
        articles_data = read_json(self.config.articles_path)
        articles = [CivilCodeArticle.model_validate(item) for item in articles_data]
        placeholder_embeddings = np.empty((len(articles), index.d), dtype="float32")
        return FaissVectorStore(index=index, articles=articles, embeddings=placeholder_embeddings)

    def search(self, store: FaissVectorStore, query: str, top_k: int = 5) -> List[SearchResult]:
        """检索法条，并结合词面证据对 FAISS 候选结果重排。

        参数：
            store: 已加载的向量库。
            query: 原始用户问题。
            top_k: 最终返回的法条数量。

        返回：
            按 dense 分数和词面分数组合排序后的检索结果。

        说明：
            FAISS 提供主要语义信号。词面重排只提供有界、确定性的精确法律术语加分，
            使检索在 evaluation 中更稳定、可解释。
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
