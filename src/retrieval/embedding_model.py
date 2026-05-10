"""Embedding model wrappers for the retrieval layer.

This module owns text-to-vector conversion for Civil Code retrieval. It exposes a
small protocol used by vector-store code, a production SentenceTransformer
implementation, and a deterministic fallback for tests/offline smoke checks. It
does not build FAISS indexes, run retrieval, or generate legal explanations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np


class EmbeddingModel(Protocol):
    """Interface for components that convert text batches into dense vectors."""

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode texts into a two-dimensional float32 vector matrix.

        Args:
            texts: Ordered text batch. The output row order must match this order.

        Returns:
            A matrix shaped ``(len(texts), embedding_dimension)``.
        """


@dataclass
class SentenceTransformerEmbeddingModel:
    """SentenceTransformer-backed embedding model for real retrieval.

    Args:
        model_name: Hugging Face or local model name/path.
        normalize_embeddings: Whether to normalize vectors during encoding. This
            should stay true when using inner-product FAISS search as cosine
            similarity approximation.
    """

    model_name: str
    normalize_embeddings: bool = True

    def __post_init__(self) -> None:
        """Load the SentenceTransformer model after dataclass initialization.

        Raises:
            ImportError or model-loading exceptions from sentence-transformers are
            allowed to propagate to the factory, where they can be converted into
            a controlled fallback when appropriate.
        """
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.model_name)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Embed texts with SentenceTransformer and return a float32 matrix."""
        embeddings = self._model.encode(
            list(texts),
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype="float32")


@dataclass
class SimpleHashEmbeddingModel:
    """Deterministic local fallback embedding model.

    This fallback is intentionally simple and is mainly for unit tests or offline
    smoke checks where downloading embedding weights is not possible. It should
    not be treated as a semantic retrieval model for final evaluation.
    """

    dimension: int = 384

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Convert texts into normalized character-hash vectors.

        Args:
            texts: Text batch to encode.

        Returns:
            Deterministic normalized vectors. Identical input text always maps to
            the same vector within one Python process.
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
    """Create the configured embedding model with a controlled local fallback.

    Args:
        model_name: SentenceTransformer model name/path from configuration.
        normalize_embeddings: Whether SentenceTransformer should normalize output.

    Returns:
        A real SentenceTransformer model if it loads successfully; otherwise a
        deterministic hash model so tests and basic commands can still run.

    Notes:
        The fallback keeps the code runnable in restricted environments, but it
        should be reported as a risk if used for retrieval evaluation or demos.
    """
    try:
        return SentenceTransformerEmbeddingModel(
            model_name=model_name,
            normalize_embeddings=normalize_embeddings,
        )
    except Exception as exc:
        print(f"warning: failed to load embedding model '{model_name}', using SimpleHashEmbeddingModel: {exc}")
        return SimpleHashEmbeddingModel()
