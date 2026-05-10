"""Command-line orchestration for building the Civil Code FAISS vector store.

This retrieval-layer module reads processed article records, embeds them, builds
the FAISS index, and persists the index artifacts. It does not parse raw source
documents, run question answering, or call an LLM.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.config import get_settings
from src.data.load_articles import load_articles
from src.retrieval.embedding_model import create_embedding_model
from src.retrieval.vectorstore import FaissVectorStoreManager, VectorStoreConfig


def build_vectorstore(
    source_articles_path: Path,
    index_path: Path,
    index_articles_path: Path,
    metadata_path: Path,
    model_name: str,
    normalize_embeddings: bool,
) -> int:
    """Build and persist the FAISS vector store.

    Args:
        source_articles_path: Processed article JSON produced by preprocessing.
        index_path: Target path for the FAISS binary index.
        index_articles_path: Target path for the article copy aligned with index rows.
        metadata_path: Target path for small vector-store metadata.
        model_name: SentenceTransformer model name/path.
        normalize_embeddings: Whether vectors should be normalized before FAISS.

    Returns:
        Number of indexed articles.

    Raises:
        File and validation errors are allowed to surface because a vector store
        built from missing or invalid article data would be unsafe for citation.
    """
    articles = load_articles(source_articles_path)
    embedding_model = create_embedding_model(
        model_name=model_name,
        normalize_embeddings=normalize_embeddings,
    )
    manager = FaissVectorStoreManager(
        VectorStoreConfig(
            index_path=index_path,
            articles_path=index_articles_path,
            metadata_path=metadata_path,
        ),
        embedding_model=embedding_model,
    )
    store = manager.build(articles)
    manager.save(store)
    return len(articles)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI arguments for vector-store construction."""
    parser = argparse.ArgumentParser(description="Build the FAISS vector store for Civil Code articles.")
    parser.add_argument("--articles", type=Path, default=None, help="Path to the processed article JSON file.")
    parser.add_argument("--index", type=Path, default=None, help="Path to write the FAISS index file.")
    parser.add_argument("--index-articles", type=Path, default=None, help="Path to write the article JSON copy aligned with index rows.")
    parser.add_argument("--metadata", type=Path, default=None, help="Path to write vector store metadata.")
    parser.add_argument("--model-name", type=str, default=None, help="Embedding model name to use.")
    parser.add_argument("--no-normalize", action="store_true", help="Disable embedding normalization.")
    return parser


def main() -> None:
    """Resolve configured paths and build the vector store from article JSON."""
    args = build_arg_parser().parse_args()
    settings = get_settings()
    articles_path = args.articles or settings.resolve_path(settings.preprocess.output_json)
    index_path = args.index or settings.resolve_path(f"{settings.paths.vectorstore_dir}/civil_code.faiss")
    index_articles_path = args.index_articles or settings.resolve_path(f"{settings.paths.vectorstore_dir}/civil_code_articles.json")
    metadata_path = args.metadata or settings.resolve_path(f"{settings.paths.vectorstore_dir}/civil_code_metadata.json")
    model_name = args.model_name or settings.retrieval.embedding_model_name
    normalize_embeddings = not args.no_normalize and settings.retrieval.normalize_embeddings

    indexed_article_count = build_vectorstore(
        source_articles_path=articles_path,
        index_path=index_path,
        index_articles_path=index_articles_path,
        metadata_path=metadata_path,
        model_name=model_name,
        normalize_embeddings=normalize_embeddings,
    )
    print(f"indexed_articles={indexed_article_count}")
    print(f"index_path={index_path}")
    print(f"index_articles_path={index_articles_path}")
    print(f"metadata_path={metadata_path}")


if __name__ == "__main__":
    main()
