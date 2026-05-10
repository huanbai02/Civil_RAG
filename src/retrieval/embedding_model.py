"""检索层使用的 embedding 模型封装。

本模块负责民法典检索中的文本向量化，提供向量库代码依赖的最小协议、
正式的 SentenceTransformer 实现，以及用于测试/离线冒烟检查的确定性 fallback。
本模块不构建 FAISS index、不执行检索，也不生成法律解释。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np


class EmbeddingModel(Protocol):
    """将文本批量转换为 dense vector 的组件接口。"""

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """将文本编码为二维 float32 向量矩阵。

        参数：
            texts: 有序文本批次，输出矩阵行顺序必须与输入顺序一致。

        返回：
            形状为 ``(len(texts), embedding_dimension)`` 的矩阵。
        """


@dataclass
class SentenceTransformerEmbeddingModel:
    """基于 SentenceTransformer 的正式检索 embedding 模型。

    参数：
        model_name: Hugging Face 模型名或本地模型路径。
        normalize_embeddings: 编码时是否归一化向量。使用内积 FAISS 近似 cosine
            similarity 时应保持为 true。
    """

    model_name: str
    normalize_embeddings: bool = True

    def __post_init__(self) -> None:
        """dataclass 初始化后加载 SentenceTransformer 模型。

        异常：
            sentence-transformers 的导入错误或模型加载异常会继续向上抛出，
            由工厂函数决定是否转换为受控 fallback。
        """
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.model_name)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """使用 SentenceTransformer 编码文本，并返回 float32 矩阵。"""
        embeddings = self._model.encode(
            list(texts),
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype="float32")


@dataclass
class SimpleHashEmbeddingModel:
    """确定性的本地 fallback embedding 模型。

    该 fallback 刻意保持简单，主要用于无法下载 embedding 权重时的单元测试或离线冒烟检查。
    它不应被当作正式 evaluation 或 demo 的语义检索模型。
    """

    dimension: int = 384

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """将文本转换为归一化字符哈希向量。

        参数：
            texts: 待编码文本批次。

        返回：
            确定性的归一化向量。同一 Python 进程内，相同输入文本总是映射到相同向量。
        """
        vectors = np.zeros((len(texts), self.dimension), dtype="float32")
        for row_index, text in enumerate(texts):
            for character in text:
                vector_index = hash(character) % self.dimension
                vectors[row_index, vector_index] += 1.0
            vector_norm = np.linalg.norm(vectors[row_index])
            if vector_norm > 0:
                vectors[row_index] /= vector_norm
        return vectors


def create_embedding_model(model_name: str, normalize_embeddings: bool = True) -> EmbeddingModel:
    """创建配置指定的 embedding 模型，并在失败时使用受控本地 fallback。

    参数：
        model_name: 配置中的 SentenceTransformer 模型名或路径。
        normalize_embeddings: SentenceTransformer 是否归一化输出向量。

    返回：
        优先返回成功加载的 SentenceTransformer 模型；否则返回确定性 hash 模型，
        保证测试和基础命令仍可运行。

    说明：
        fallback 能提高受限环境下的可运行性，但如果它被用于检索 evaluation 或 demo，
        应在结果中明确说明这是风险。
    """
    try:
        return SentenceTransformerEmbeddingModel(
            model_name=model_name,
            normalize_embeddings=normalize_embeddings,
        )
    except Exception as exc:
        print(f"警告：加载 embedding 模型 {model_name!r} 失败，改用 SimpleHashEmbeddingModel：{exc}")
        return SimpleHashEmbeddingModel()
