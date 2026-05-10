"""校验民法典 evaluation question set。

脚本检查 JSON 结构、问题 ID 连续性、重复问题、场景和难度分布，以及 gold articles
是否存在于已解析的民法典法条数据中。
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
    """从 UTF-8 JSON 文件读取数据。"""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def validate_eval_set(eval_path: Path, articles_path: Path, expected_count: int = 100) -> tuple[list[str], dict[str, Any]]:
    """根据已解析法条校验 evaluation set。

    Args:
        eval_path: evaluation question JSON 文件路径。
        articles_path: 已解析民法典法条 JSON 文件路径。
        expected_count: 期望的评估样本数量。

    Returns:
        ``(errors, summary)`` 元组。``errors`` 为空表示校验通过；``summary``
        包含场景分布、难度分布和聚合计数。
    """
    errors: list[str] = []
    if not articles_path.exists():
        errors.append(f"未找到法条数据：{articles_path}。请先运行 python scripts/01_preprocess.py。")
        return errors, {}
    if not eval_path.exists():
        errors.append(f"未找到 evaluation set：{eval_path}")
        return errors, {}

    articles = load_json(articles_path)
    article_numbers = {article.get("article_number") for article in articles}
    questions = load_json(eval_path)

    if not isinstance(questions, list):
        errors.append("evaluation set 必须是 JSON list。")
        return errors, {}

    if len(questions) != expected_count:
        errors.append(f"期望 {expected_count} 条问题，实际发现 {len(questions)} 条。")

    expected_ids = [f"q{i:03d}" for i in range(1, len(questions) + 1)]
    actual_ids = [item.get("question_id") for item in questions if isinstance(item, dict)]
    if actual_ids != expected_ids:
        errors.append("question_id 必须从 q001 开始连续递增。")

    question_texts = [item.get("question") for item in questions if isinstance(item, dict)]
    duplicate_questions = sorted([question for question, count in Counter(question_texts).items() if count > 1])
    if duplicate_questions:
        errors.append(f"发现重复问题文本：{duplicate_questions}")

    scenario_counter: Counter[str] = Counter()
    difficulty_counter: Counter[str] = Counter()
    multi_gold_count = 0
    out_of_scope_count = 0
    invalid_gold_articles: list[tuple[str, str]] = []

    for index, item in enumerate(questions, start=1):
        if not isinstance(item, dict):
            errors.append(f"第 {index} 项不是 object。")
            continue
        question_id = item.get("question_id", f"#{index}")
        missing_fields = [field for field in REQUIRED_FIELDS if field not in item]
        if missing_fields:
            errors.append(f"{question_id}: 缺少字段 {missing_fields}")
            continue

        scenario = item["scenario"]
        difficulty = item["difficulty"]
        gold_articles = item["gold_articles"]
        scenario_counter[scenario] += 1
        difficulty_counter[difficulty] += 1

        if difficulty not in ALLOWED_DIFFICULTIES:
            errors.append(f"{question_id}: 非法 difficulty {difficulty!r}")
        if not isinstance(gold_articles, list):
            errors.append(f"{question_id}: gold_articles 必须是 list")
            continue
        if len(gold_articles) > 4:
            errors.append(f"{question_id}: gold_articles 超过 4 个")
        if len(gold_articles) >= 2:
            multi_gold_count += 1

        if scenario == "超出范围":
            out_of_scope_count += 1
            if gold_articles:
                errors.append(f"{question_id}: 超出范围问题的 gold_articles 必须为空")
        else:
            if not gold_articles:
                errors.append(f"{question_id}: 非超出范围问题至少需要一个 gold article")

        for article_number in gold_articles:
            if article_number not in article_numbers:
                invalid_gold_articles.append((question_id, article_number))

    if invalid_gold_articles:
        errors.append(f"以下 gold_articles 不存在于已解析民法典数据中：{invalid_gold_articles}")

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
    """写入 Markdown 格式的 evaluation set 校验摘要。"""
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Evaluation Set 校验摘要",
        "",
        "## 校验结果",
        "",
        "通过" if not errors else "失败",
        "",
        "## 基础统计",
        "",
        f"- Evaluation 文件：`{summary.get('eval_path', '')}`",
        f"- 法条文件：`{summary.get('articles_path', '')}`",
        f"- 问题数量：{summary.get('question_count', 0)}",
        f"- 已解析民法典法条数量：{summary.get('article_count', 0)}",
        f"- 多 gold articles 问题数量：{summary.get('multi_gold_count', 0)}",
        f"- 超出范围问题数量：{summary.get('out_of_scope_count', 0)}",
        f"- 重复问题数量：{summary.get('duplicate_question_count', 0)}",
        f"- 非法 gold articles 数量：{summary.get('invalid_gold_count', 0)}",
        "",
        "## 场景分布",
        "",
    ]
    for scenario, count in summary.get("scenario_counts", {}).items():
        lines.append(f"- {scenario}: {count}")
    lines.extend(["", "## 难度分布", ""])
    for difficulty, count in summary.get("difficulty_counts", {}).items():
        lines.append(f"- {difficulty}: {count}")
    lines.extend(["", "## 错误列表", ""])
    if errors:
        lines.extend(f"- {error}" for error in errors)
    else:
        lines.append("- 无")
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="校验民法典 evaluation question set。")
    parser.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL_PATH, help="evaluation question JSON 文件路径。")
    parser.add_argument("--articles-path", type=Path, default=DEFAULT_ARTICLES_PATH, help="已解析民法典法条 JSON 文件路径。")
    parser.add_argument("--summary-path", type=Path, default=DEFAULT_SUMMARY_PATH, help="Markdown 校验摘要输出路径。")
    parser.add_argument("--expected-count", type=int, default=100, help="期望的 evaluation 样本数量。")
    return parser.parse_args()


def main() -> None:
    """校验 evaluation set 并写入摘要报告。"""
    args = parse_args()
    errors, summary = validate_eval_set(args.eval_path, args.articles_path, args.expected_count)
    write_summary(args.summary_path, errors, summary)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if errors:
        print("校验错误：")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)
    print(f"校验通过。摘要已写入：{args.summary_path}")


if __name__ == "__main__":
    main()
