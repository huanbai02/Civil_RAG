"""Command-line interface for running one Civil Code question.

In stage 4 this script supports the three coursework strategies: prompt-only,
Basic RAG, and Structured RAG. It keeps side effects explicit: RAG strategies
load the vector store, all strategies call the configured LLM client, and results
are printed to the terminal for quick debugging.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow direct execution via ``python scripts/03_run_single_query.py`` from the
# project root without installing the project as a package.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_settings
from src.llm.llm_client import create_llm_client_from_settings
from src.rag.strategies import create_strategy
from src.retrieval.retriever import load_default_retriever


VALID_STRATEGIES = ["prompt_only", "basic_rag", "structured_rag"]


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI arguments for the single-query strategy runner."""
    parser = argparse.ArgumentParser(description="Run one Civil Code question with a selected strategy.")
    parser.add_argument("--question", type=str, required=True, help="User question to answer.")
    parser.add_argument(
        "--strategy",
        type=str,
        default="structured_rag",
        choices=VALID_STRATEGIES,
        help="Modelling strategy to run.",
    )
    parser.add_argument("--top-k", type=int, default=None, help="Override the number of retrieved articles.")
    parser.add_argument("--index", type=Path, default=None, help="Optional custom FAISS index path.")
    parser.add_argument("--articles", type=Path, default=None, help="Optional custom index-aligned article JSON path.")
    parser.add_argument("--metadata", type=Path, default=None, help="Optional custom vector-store metadata path.")
    return parser


def main() -> None:
    """Resolve configured components, run the selected strategy, and print output."""
    args = build_arg_parser().parse_args()
    settings = get_settings()
    top_k = args.top_k or settings.retrieval.top_k
    llm_client = create_llm_client_from_settings()

    retriever = None
    if args.strategy != "prompt_only":
        retriever = load_default_retriever(
            index_path=args.index,
            articles_path=args.articles,
            metadata_path=args.metadata,
        )
    strategy = create_strategy(args.strategy, llm_client=llm_client, retriever=retriever)
    answer = strategy.run(args.question, top_k=top_k)

    print(f"question={answer.question}")
    print(f"strategy={answer.strategy}")
    print(f"model={answer.model_name}")
    print(f"latency_ms={answer.latency_ms:.2f}" if answer.latency_ms is not None else "latency_ms=")
    print("\n=== Answer ===")
    print(answer.answer_text)

    if answer.retrieved_articles:
        print("\n=== Retrieved Articles ===")
        for index, article in enumerate(answer.retrieved_articles, start=1):
            print(f"[{index}] {article.article_number} score={article.score:.4f} book={article.book} chapter={article.chapter}")
            print(article.article_text[:240].replace("\n", " "))
            print("-" * 80)


if __name__ == "__main__":
    main()
