"""Command-line runner for sample batch evaluation.

This script loads the evaluation question set, constructs the selected RAG
strategies, runs them on a small sample by default, and writes predictions plus
metric CSV files. It intentionally defaults to a small limit to avoid excessive
LLM API calls during development.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow direct execution via ``python scripts/04_run_evaluation.py`` from the
# project root without installing the project as a package.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_settings
from src.evaluation.run_evaluation import load_eval_questions, run_evaluation
from src.llm.llm_client import create_llm_client_from_settings
from src.rag.strategies import create_strategy
from src.retrieval.retriever import load_default_retriever


DEFAULT_STRATEGIES = ["prompt_only", "basic_rag", "structured_rag"]


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI arguments for batch evaluation."""
    parser = argparse.ArgumentParser(description="Run sample evaluation for Civil Code RAG strategies.")
    parser.add_argument("--questions", type=Path, default=None, help="Evaluation question JSON path.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for evaluation artifacts.")
    parser.add_argument("--strategies", nargs="+", default=DEFAULT_STRATEGIES, help="Strategies to evaluate.")
    parser.add_argument("--limit", type=int, default=3, help="Question limit for development runs.")
    parser.add_argument("--top-k", type=int, default=None, help="Retrieval top-k.")
    return parser


def main() -> None:
    """Construct strategies, run evaluation, and print generated artifact paths."""
    args = build_arg_parser().parse_args()
    settings = get_settings()
    question_path = args.questions or settings.resolve_path("data/evaluation/eval_questions_sample.json")
    output_dir = args.output_dir or settings.resolve_path(settings.evaluation.output_dir)
    top_k = args.top_k or settings.retrieval.top_k

    questions = load_eval_questions(question_path, limit=args.limit)
    llm_client = create_llm_client_from_settings()
    retriever = None
    if any(strategy_name != "prompt_only" for strategy_name in args.strategies):
        retriever = load_default_retriever()
    strategies = {
        strategy_name: create_strategy(strategy_name, llm_client=llm_client, retriever=retriever)
        for strategy_name in args.strategies
    }

    result = run_evaluation(
        questions=questions,
        strategies=strategies,
        output_dir=output_dir,
        top_k=top_k,
    )
    print(f"predictions_path={result.predictions_path}")
    print(f"metrics_by_question_path={result.metrics_by_question_path}")
    print(f"metrics_by_strategy_path={result.metrics_by_strategy_path}")


if __name__ == "__main__":
    main()
