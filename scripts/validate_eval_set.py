"""Validate the Civil Code evaluation question set.

This script checks JSON structure, question IDs, duplicate questions, scenario and
difficulty distributions, and whether gold article numbers exist in the parsed
Civil Code article data.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVAL_PATH = PROJECT_ROOT / "data" / "evaluation" / "eval_questions.json"
DEFAULT_ARTICLES_PATH = PROJECT_ROOT / "data" / "processed" / "civil_code_articles.json"
DEFAULT_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "evaluation_results" / "eval_set_summary.md"
ALLOWED_DIFFICULTIES = {"easy", "medium", "hard"}
REQUIRED_FIELDS = ["question_id", "question", "scenario", "gold_articles", "difficulty", "expected_behavior"]


def load_json(path: Path) -> Any:
    """Load JSON from a UTF-8 encoded file."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def validate_eval_set(eval_path: Path, articles_path: Path, expected_count: int = 100) -> tuple[list[str], dict[str, Any]]:
    """Validate an evaluation set against parsed Civil Code article numbers.

    Args:
        eval_path: Path to the evaluation question JSON file.
        articles_path: Path to parsed Civil Code article JSON.
        expected_count: Expected number of evaluation samples.

    Returns:
        A tuple of ``(errors, summary)``. ``errors`` is empty when validation
        succeeds. ``summary`` contains distributions and aggregate counts.
    """
    errors: list[str] = []
    if not articles_path.exists():
        errors.append(f"Article data not found: {articles_path}. Run python scripts/01_preprocess.py first.")
        return errors, {}
    if not eval_path.exists():
        errors.append(f"Evaluation set not found: {eval_path}")
        return errors, {}

    articles = load_json(articles_path)
    article_numbers = {article.get("article_number") for article in articles}
    questions = load_json(eval_path)

    if not isinstance(questions, list):
        errors.append("Evaluation set must be a JSON list.")
        return errors, {}

    if len(questions) != expected_count:
        errors.append(f"Expected {expected_count} questions, found {len(questions)}.")

    expected_ids = [f"q{i:03d}" for i in range(1, len(questions) + 1)]
    actual_ids = [item.get("question_id") for item in questions if isinstance(item, dict)]
    if actual_ids != expected_ids:
        errors.append("question_id values are not continuous from q001 to q100.")

    question_texts = [item.get("question") for item in questions if isinstance(item, dict)]
    duplicate_questions = sorted([question for question, count in Counter(question_texts).items() if count > 1])
    if duplicate_questions:
        errors.append(f"Duplicate question text found: {duplicate_questions}")

    scenario_counter: Counter[str] = Counter()
    difficulty_counter: Counter[str] = Counter()
    multi_gold_count = 0
    out_of_scope_count = 0
    invalid_gold_articles: list[tuple[str, str]] = []

    for index, item in enumerate(questions, start=1):
        if not isinstance(item, dict):
            errors.append(f"Item {index} is not an object.")
            continue
        question_id = item.get("question_id", f"#{index}")
        missing_fields = [field for field in REQUIRED_FIELDS if field not in item]
        if missing_fields:
            errors.append(f"{question_id}: missing fields {missing_fields}")
            continue

        scenario = item["scenario"]
        difficulty = item["difficulty"]
        gold_articles = item["gold_articles"]
        scenario_counter[scenario] += 1
        difficulty_counter[difficulty] += 1

        if difficulty not in ALLOWED_DIFFICULTIES:
            errors.append(f"{question_id}: invalid difficulty {difficulty!r}")
        if not isinstance(gold_articles, list):
            errors.append(f"{question_id}: gold_articles must be a list")
            continue
        if len(gold_articles) > 4:
            errors.append(f"{question_id}: gold_articles has more than 4 entries")
        if len(gold_articles) >= 2:
            multi_gold_count += 1

        if scenario == "超出范围":
            out_of_scope_count += 1
            if gold_articles:
                errors.append(f"{question_id}: out-of-scope question must have empty gold_articles")
        else:
            if not gold_articles:
                errors.append(f"{question_id}: non-out-of-scope question must have at least one gold article")

        for article_number in gold_articles:
            if article_number not in article_numbers:
                invalid_gold_articles.append((question_id, article_number))

    if invalid_gold_articles:
        errors.append(f"Invalid gold_articles not found in parsed Civil Code data: {invalid_gold_articles}")

    summary = {
        "eval_path": str(eval_path),
        "articles_path": str(articles_path),
        "question_count": len(questions),
        "article_count": len(articles),
        "scenario_counts": dict(sorted(scenario_counter.items())),
        "difficulty_counts": dict(sorted(difficulty_counter.items())),
        "multi_gold_count": multi_gold_count,
        "out_of_scope_count": out_of_scope_count,
        "duplicate_question_count": len(duplicate_questions),
        "invalid_gold_count": len(invalid_gold_articles),
    }
    return errors, summary


def write_summary(summary_path: Path, errors: list[str], summary: dict[str, Any]) -> None:
    """Write a Markdown validation summary."""
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Evaluation Set Summary",
        "",
        "## Validation result",
        "",
        "PASS" if not errors else "FAIL",
        "",
        "## Basic counts",
        "",
        f"- Evaluation file: `{summary.get('eval_path', '')}`",
        f"- Article file: `{summary.get('articles_path', '')}`",
        f"- Question count: {summary.get('question_count', 0)}",
        f"- Parsed Civil Code article count: {summary.get('article_count', 0)}",
        f"- Questions with multiple gold articles: {summary.get('multi_gold_count', 0)}",
        f"- Out-of-scope questions: {summary.get('out_of_scope_count', 0)}",
        f"- Duplicate questions: {summary.get('duplicate_question_count', 0)}",
        f"- Invalid gold articles: {summary.get('invalid_gold_count', 0)}",
        "",
        "## Scenario distribution",
        "",
    ]
    for scenario, count in summary.get("scenario_counts", {}).items():
        lines.append(f"- {scenario}: {count}")
    lines.extend(["", "## Difficulty distribution", ""])
    for difficulty, count in summary.get("difficulty_counts", {}).items():
        lines.append(f"- {difficulty}: {count}")
    lines.extend(["", "## Errors", ""])
    if errors:
        lines.extend(f"- {error}" for error in errors)
    else:
        lines.append("- None")
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Validate Civil Code evaluation question set.")
    parser.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument("--articles-path", type=Path, default=DEFAULT_ARTICLES_PATH)
    parser.add_argument("--summary-path", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--expected-count", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    """Validate the evaluation set and write a summary report."""
    args = parse_args()
    errors, summary = validate_eval_set(args.eval_path, args.articles_path, args.expected_count)
    write_summary(args.summary_path, errors, summary)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if errors:
        print("Validation errors:")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)
    print(f"Validation passed. Summary written to {args.summary_path}")


if __name__ == "__main__":
    main()
