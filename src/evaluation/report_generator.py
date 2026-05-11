"""Evaluation 结果聚合与 Markdown 报告生成。

本模块只读取已有 evaluation 输出文件，生成确定性的聚合指标和中文报告。
本模块不调用 LLM、不重新运行策略，也不判断法律结论正确性。
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from src.utils.io import ensure_parent_dir

SCENARIO_METRIC_COLUMNS = [
    "top1_article_hit_rate",
    "top3_article_recall",
    "top5_article_recall",
    "cited_article_accuracy",
    "hallucinated_article_rate",
    "invalid_citation_count",
    "unsupported_citation_count",
    "answer_check_pass_rate",
    "average_warning_count",
    "disclaimer_inclusion_rate",
    "format_completeness",
    "average_latency_ms",
]

METRIC_SOURCE_MAP = {
    "top1_article_hit_rate": "top1_article_hit",
    "top3_article_recall": "top3_article_recall",
    "top5_article_recall": "top5_article_recall",
    "cited_article_accuracy": "cited_article_accuracy",
    "hallucinated_article_rate": "hallucinated_article_rate",
    "invalid_citation_count": "invalid_citation_count",
    "unsupported_citation_count": "unsupported_citation_count",
    "answer_check_pass_rate": "answer_check_passed",
    "average_warning_count": "answer_warning_count",
    "disclaimer_inclusion_rate": "disclaimer_inclusion",
    "format_completeness": "format_completeness",
    "average_latency_ms": "latency_ms",
}


class EvaluationOutputMissingError(FileNotFoundError):
    """必要 evaluation 输出文件缺失时抛出的清晰错误。"""


@dataclass
class EvaluationOutputs:
    """报告生成所需的 evaluation 输出内容。"""

    predictions: list[dict]
    metrics_by_question: list[dict]
    metrics_by_strategy: list[dict]


def load_evaluation_outputs(output_dir: Path) -> EvaluationOutputs:
    """从输出目录读取 predictions 和 metrics CSV。

    Args:
        output_dir: evaluation 输出目录。

    Returns:
        已解析的 predictions、逐问题指标和按策略指标。

    Raises:
        EvaluationOutputMissingError: 任一必要文件不存在。
    """
    predictions_path = output_dir / "predictions.json"
    metrics_by_question_path = output_dir / "metrics_by_question.csv"
    metrics_by_strategy_path = output_dir / "metrics_by_strategy.csv"
    for path in [predictions_path, metrics_by_question_path, metrics_by_strategy_path]:
        if not path.exists():
            raise EvaluationOutputMissingError(f"缺少 evaluation 输出文件：{path.name}。请先运行 scripts/04_run_evaluation.py。")
    return EvaluationOutputs(
        predictions=json.loads(predictions_path.read_text(encoding="utf-8")),
        metrics_by_question=read_csv_rows(metrics_by_question_path),
        metrics_by_strategy=read_csv_rows(metrics_by_strategy_path),
    )


def read_csv_rows(path: Path) -> list[dict]:
    """读取 CSV 为字典列表。"""
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_csv_rows(path: Path, rows: Sequence[dict]) -> None:
    """按稳定列顺序写出 CSV。"""
    ensure_parent_dir(path)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row.keys()))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_metrics_by_scenario(metric_rows: Sequence[dict]) -> list[dict]:
    """按 scenario 聚合逐问题指标。"""
    return aggregate_metric_rows(metric_rows, group_keys=["scenario"])


def aggregate_metrics_by_strategy_and_scenario(metric_rows: Sequence[dict]) -> list[dict]:
    """按 strategy + scenario 聚合逐问题指标。"""
    return aggregate_metric_rows(metric_rows, group_keys=["strategy", "scenario"])


def aggregate_metric_rows(metric_rows: Sequence[dict], group_keys: Sequence[str]) -> list[dict]:
    """按指定维度聚合指标行。

    question_count 表示该分组中的指标行数量；success_count/error_count 根据 error 字段统计。
    指标使用简单平均，invalid/unsupported citation count 和 warning count 表示平均每行数量。
    """
    grouped: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    for row in metric_rows:
        grouped[tuple(str(row.get(key, "")) for key in group_keys)].append(row)

    aggregated_rows: list[dict] = []
    for group_value, rows in sorted(grouped.items(), key=lambda item: item[0]):
        aggregated_row = {key: value for key, value in zip(group_keys, group_value)}
        aggregated_row["question_count"] = len(rows)
        aggregated_row["success_count"] = sum(1 for row in rows if not str(row.get("error", "")).strip())
        aggregated_row["error_count"] = sum(1 for row in rows if str(row.get("error", "")).strip())
        for output_name in SCENARIO_METRIC_COLUMNS:
            source_name = METRIC_SOURCE_MAP[output_name]
            source_values = [to_float(row.get(source_name, 0.0)) for row in rows]
            if output_name in {"invalid_citation_count", "unsupported_citation_count"}:
                aggregated_row[output_name] = round(sum(source_values), 6)
            else:
                aggregated_row[output_name] = round(average(source_values), 6)
        aggregated_rows.append(aggregated_row)
    return aggregated_rows


def generate_evaluation_report(
    output_dir: Path,
    eval_set_path: Path | None = None,
    strategies: Sequence[str] | None = None,
    top_k: int | None = None,
) -> Path:
    """基于已有 evaluation 输出生成中文 Markdown 报告。

    Args:
        output_dir: 包含 predictions.json 和 metrics CSV 的目录。
        eval_set_path: 可选 evaluation set 路径，仅用于报告说明。
        strategies: 可选策略列表；未传入时从 metrics 中推断。
        top_k: 可选 top-k，仅用于报告说明。

    Returns:
        生成的 `evaluation_report.md` 路径。
    """
    outputs = load_evaluation_outputs(output_dir)
    scenario_rows = aggregate_metrics_by_scenario(outputs.metrics_by_question)
    strategy_scenario_rows = aggregate_metrics_by_strategy_and_scenario(outputs.metrics_by_question)
    write_csv_rows(output_dir / "metrics_by_scenario.csv", scenario_rows)
    write_csv_rows(output_dir / "metrics_by_strategy_and_scenario.csv", strategy_scenario_rows)

    inferred_strategies = strategies or sorted({row.get("strategy", "") for row in outputs.metrics_by_question if row.get("strategy")})
    report_text = build_report_markdown(
        outputs=outputs,
        scenario_rows=scenario_rows,
        strategy_scenario_rows=strategy_scenario_rows,
        eval_set_path=eval_set_path,
        strategies=inferred_strategies,
        top_k=top_k,
    )
    report_path = output_dir / "evaluation_report.md"
    ensure_parent_dir(report_path)
    report_path.write_text(report_text, encoding="utf-8")
    return report_path


def build_report_markdown(
    outputs: EvaluationOutputs,
    scenario_rows: Sequence[dict],
    strategy_scenario_rows: Sequence[dict],
    eval_set_path: Path | None,
    strategies: Sequence[str],
    top_k: int | None,
) -> str:
    """组装 evaluation Markdown 报告文本。"""
    sample_count = len({record.get("question_id") for record in outputs.predictions})
    strategy_text = ", ".join(strategies) if strategies else "从 metrics 推断"
    lines = [
        "# Civil_RAG Evaluation 报告",
        "",
        "## 本次 evaluation 基本信息",
        "",
        f"- Evaluation set 路径：`{eval_set_path or '未提供'}`",
        f"- 样本数量：{sample_count}",
        f"- 策略列表：{strategy_text}",
        f"- top-k：{top_k if top_k is not None else '未提供'}`".replace("`", ""),
        "- 报告来源：已有 predictions.json、metrics_by_question.csv 和 metrics_by_strategy.csv",
        "",
        "## 总体策略对比",
        "",
        markdown_table(outputs.metrics_by_strategy),
        "",
        "## Scenario-level 指标",
        "",
        markdown_table(scenario_rows),
        "",
        "## Strategy + Scenario 指标",
        "",
        markdown_table(strategy_scenario_rows),
        "",
        "## Invalid citation 案例",
        "",
        format_case_list(select_cases(outputs.predictions, outputs.metrics_by_question, lambda row: to_float(row.get("invalid_citation_count")) > 0), "未发现 invalid citation 案例。"),
        "",
        "## Unsupported citation 案例",
        "",
        format_case_list(select_cases(outputs.predictions, outputs.metrics_by_question, lambda row: to_float(row.get("unsupported_citation_count")) > 0), "未发现 unsupported citation 案例。"),
        "",
        "## Answer check 未通过案例",
        "",
        format_case_list(select_cases(outputs.predictions, outputs.metrics_by_question, lambda row: to_float(row.get("answer_check_passed")) == 0 and not str(row.get("error", "")).strip()), "未发现 answer_check 未通过案例。"),
        "",
        "## Warning 数量较多案例",
        "",
        format_case_list(select_top_warning_cases(outputs.predictions, outputs.metrics_by_question), "未发现 warning 案例。"),
        "",
        "## 典型成功案例",
        "",
        format_case_list(select_cases(outputs.predictions, outputs.metrics_by_question, is_success_case, limit=5), "未发现可展示成功案例。"),
        "",
        "## 典型失败案例",
        "",
        format_case_list(select_cases(outputs.predictions, outputs.metrics_by_question, is_failure_case, limit=5), "未发现明显失败案例。"),
        "",
        "## 简短工程结论",
        "",
        build_engineering_conclusion(outputs.metrics_by_question),
        "",
        "## 项目边界说明",
        "",
        "本系统只提供《中华人民共和国民法典》条文检索和一般性解释，用于工程展示与学习参考，不构成正式法律意见，也不能替代律师判断。报告中的指标是检索、引用、格式和运行稳定性的工程指标，不代表系统回答具有正式法律正确性。",
        "",
    ]
    return "\n".join(lines)


def markdown_table(rows: Sequence[dict], max_rows: int = 30) -> str:
    """将字典列表转成 Markdown 表格。"""
    rows = list(rows)[:max_rows]
    if not rows:
        return "_无数据。_"
    columns = list(dict.fromkeys(key for row in rows for key in row.keys()))
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = ["| " + " | ".join(format_cell(row.get(column, "")) for column in columns) + " |" for row in rows]
    return "\n".join([header, separator, *body])


def select_cases(predictions: Sequence[dict], metric_rows: Sequence[dict], predicate, limit: int = 5) -> list[dict]:
    """根据指标行筛选案例，并合并对应 prediction 信息。"""
    prediction_index = {
        (record.get("question_id"), record.get("strategy")): record
        for record in predictions
    }
    cases = []
    for row in metric_rows:
        if predicate(row):
            prediction = prediction_index.get((row.get("question_id"), row.get("strategy")), {})
            cases.append({"metrics": row, "prediction": prediction})
        if len(cases) >= limit:
            break
    return cases


def select_top_warning_cases(predictions: Sequence[dict], metric_rows: Sequence[dict], limit: int = 5) -> list[dict]:
    """选择 warning 数量最多的案例。"""
    sorted_rows = sorted(metric_rows, key=lambda row: to_float(row.get("answer_warning_count")), reverse=True)
    return select_cases(predictions, sorted_rows, lambda row: to_float(row.get("answer_warning_count")) > 0, limit=limit)


def format_case_list(cases: Sequence[dict], empty_message: str) -> str:
    """将案例列表格式化为 Markdown。"""
    if not cases:
        return empty_message
    blocks = []
    for case in cases:
        metrics = case.get("metrics", {})
        prediction = case.get("prediction", {})
        answer = prediction.get("answer") or {}
        answer_check = answer.get("answer_check") or {}
        warnings = answer_check.get("warnings") or []
        error = prediction.get("error") or metrics.get("error") or ""
        blocks.append(
            "\n".join(
                [
                    f"- 问题 ID：{metrics.get('question_id', '')} | 策略：{metrics.get('strategy', '')} | 场景：{metrics.get('scenario', '')}",
                    f"  - 问题：{prediction.get('question', '')}",
                    f"  - invalid={metrics.get('invalid_citation_count', 0)}，unsupported={metrics.get('unsupported_citation_count', 0)}，warnings={metrics.get('answer_warning_count', 0)}，error={error or '无'}",
                    f"  - 自检 warning：{'; '.join(warnings) if warnings else '无'}",
                ]
            )
        )
    return "\n".join(blocks)


def is_success_case(row: dict) -> bool:
    """定义报告中可展示的典型成功案例。"""
    return (
        not str(row.get("error", "")).strip()
        and to_float(row.get("answer_check_passed")) >= 1.0
        and to_float(row.get("top3_article_recall")) > 0
        and to_float(row.get("invalid_citation_count")) == 0
        and to_float(row.get("unsupported_citation_count")) == 0
    )


def is_failure_case(row: dict) -> bool:
    """定义报告中可展示的典型失败案例。"""
    return (
        bool(str(row.get("error", "")).strip())
        or to_float(row.get("invalid_citation_count")) > 0
        or to_float(row.get("unsupported_citation_count")) > 0
        or to_float(row.get("answer_check_passed")) == 0
    )


def build_engineering_conclusion(metric_rows: Sequence[dict]) -> str:
    """基于工程指标生成谨慎的固定结论文本。"""
    total = len(metric_rows)
    error_count = sum(1 for row in metric_rows if str(row.get("error", "")).strip())
    invalid_total = sum(to_float(row.get("invalid_citation_count")) for row in metric_rows)
    unsupported_total = sum(to_float(row.get("unsupported_citation_count")) for row in metric_rows)
    pass_rate = average(to_float(row.get("answer_check_passed")) for row in metric_rows) if metric_rows else 0.0
    return (
        f"本次输出共包含 {total} 条策略-问题结果，其中错误行 {error_count} 条。"
        f"回答自检平均通过率为 {pass_rate:.2f}，invalid citation 总数为 {invalid_total:.0f}，"
        f"unsupported citation 总数为 {unsupported_total:.0f}。这些结果用于观察 RAG 工程链路的检索、引用和格式稳定性，"
        "不用于证明模型回答的正式法律正确性。"
    )


def format_cell(value: object) -> str:
    """格式化 Markdown 表格单元格。"""
    text = str(value)
    return text.replace("\n", " ").replace("|", "\\|")


def to_float(value: object) -> float:
    """安全转换数值字段。"""
    try:
        if value in (None, ""):
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def average(values: Iterable[float]) -> float:
    """计算均值；空序列返回 0。"""
    values = list(values)
    if not values:
        return 0.0
    return sum(values) / len(values)
