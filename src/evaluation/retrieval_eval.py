"""Retrieval-only evaluation for Civil_RAG.

本模块只评估检索器本身的法条召回效果，不调用 LLM、不生成回答，也不修改
原始 evaluation set。输出用于比较 dense、BM25 和 hybrid 三种检索模式的检索质量。
"""
from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from src.schemas import EvaluationQuestion, RetrievedArticle
from src.utils.io import ensure_parent_dir, write_json


QUESTION_FIELDNAMES = [
    "question_id",
    "question",
    "scenario",
    "difficulty",
    "retrieval_mode",
    "gold_articles",
    "retrieved_articles",
    "is_evaluated",
    "skipped_out_of_scope",
    "top1_hit",
    "recall_at_3",
    "recall_at_5",
    "recall_at_10",
    "mrr",
    "gold_coverage_at_5",
    "retrieval_latency_ms",
    "error",
]

AGGREGATE_FIELDNAMES = [
    "retrieval_mode",
    "question_count",
    "evaluated_question_count",
    "skipped_out_of_scope_count",
    "error_count",
    "top1_hit_rate",
    "recall_at_3",
    "recall_at_5",
    "recall_at_10",
    "mean_mrr",
    "mean_gold_coverage_at_5",
    "average_retrieval_latency_ms",
]

AGGREGATE_SCENARIO_FIELDNAMES = ["retrieval_mode", "scenario", *AGGREGATE_FIELDNAMES[1:]]


@dataclass
class RetrievalEvaluationRunResult:
    """一次 retrieval-only evaluation 生成的文件路径。"""

    metrics_by_question_path: Path
    metrics_by_mode_path: Path
    metrics_by_mode_and_scenario_path: Path
    predictions_path: Path
    report_path: Path


def load_retrieval_eval_questions(path: Path, limit: int | None = None) -> list[EvaluationQuestion]:
    """读取 retrieval-only evaluation 使用的问题集。"""
    records = json.loads(path.read_text(encoding="utf-8"))
    selected = records[:limit] if limit else records
    return [EvaluationQuestion.model_validate(record) for record in selected]


def compute_retrieval_only_metrics(retrieved_articles: Sequence[RetrievedArticle], gold_articles: Sequence[str]) -> dict[str, float | str]:
    """根据检索法条和 gold_articles 计算单题检索指标。

    gold_articles 为空时表示该问题不参与检索召回计算，返回空字符串占位，
    避免聚合阶段把超出范围问题计入 recall 分母。
    """
    if not gold_articles:
        return {
            "top1_hit": "",
            "recall_at_3": "",
            "recall_at_5": "",
            "recall_at_10": "",
            "mrr": "",
            "gold_coverage_at_5": "",
        }

    gold_set = set(gold_articles)
    retrieved_numbers = [article.article_number for article in retrieved_articles]
    return {
        "top1_hit": 1.0 if retrieved_numbers[:1] and retrieved_numbers[0] in gold_set else 0.0,
        "recall_at_3": recall_at_k(retrieved_numbers, gold_set, 3),
        "recall_at_5": recall_at_k(retrieved_numbers, gold_set, 5),
        "recall_at_10": recall_at_k(retrieved_numbers, gold_set, 10),
        "mrr": reciprocal_rank(retrieved_numbers, gold_set),
        "gold_coverage_at_5": recall_at_k(retrieved_numbers, gold_set, 5),
    }


def recall_at_k(retrieved_numbers: Sequence[str], gold_set: set[str], k: int) -> float:
    """计算 top-k 检索结果对 gold articles 的覆盖率。"""
    if not gold_set:
        return 0.0
    hits = set(retrieved_numbers[:k]) & gold_set
    return len(hits) / len(gold_set)


def reciprocal_rank(retrieved_numbers: Sequence[str], gold_set: set[str]) -> float:
    """计算第一个 gold article 命中的倒数排名。"""
    for rank, article_number in enumerate(retrieved_numbers, start=1):
        if article_number in gold_set:
            return 1.0 / rank
    return 0.0


def evaluate_question_with_retriever(question: EvaluationQuestion, retrieval_mode: str, retriever: object, top_k: int = 10) -> dict:
    """对单个问题运行一次检索，并返回 question-level 指标行。"""
    start = time.perf_counter()
    is_out_of_scope = question.scenario == "超出范围" or not question.gold_articles
    base_row = {
        "question_id": question.question_id,
        "question": question.question,
        "scenario": question.scenario,
        "difficulty": question.difficulty,
        "retrieval_mode": retrieval_mode,
        "gold_articles": list(question.gold_articles),
        "retrieved_articles": [],
        "is_evaluated": False,
        "skipped_out_of_scope": bool(is_out_of_scope),
        "top1_hit": "",
        "recall_at_3": "",
        "recall_at_5": "",
        "recall_at_10": "",
        "mrr": "",
        "gold_coverage_at_5": "",
        "retrieval_latency_ms": 0.0,
        "error": "",
    }
    try:
        result = retriever.retrieve(question.question, top_k=top_k)
        retrieved_articles = list(getattr(result, "retrieved_articles", []))
        retrieved_numbers = [article.article_number for article in retrieved_articles]
        latency_ms = (time.perf_counter() - start) * 1000
        metrics = compute_retrieval_only_metrics(retrieved_articles, question.gold_articles)
        base_row.update(
            {
                "retrieved_articles": retrieved_numbers,
                "is_evaluated": not is_out_of_scope,
                "retrieval_latency_ms": latency_ms,
                **metrics,
            }
        )
    except Exception as exc:
        base_row["error"] = str(exc)
        base_row["retrieval_latency_ms"] = (time.perf_counter() - start) * 1000
        base_row["skipped_out_of_scope"] = False
    return base_row


def run_retrieval_evaluation(
    questions: Sequence[dict | EvaluationQuestion],
    retrievers: Mapping[str, object],
    output_dir: Path,
    top_k: int = 10,
    eval_path: Path | None = None,
    limit: int | None = None,
) -> RetrievalEvaluationRunResult:
    """运行 retrieval-only evaluation 并写出 CSV、JSON 和 Markdown 报告。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    validated_questions = [
        question if isinstance(question, EvaluationQuestion) else EvaluationQuestion.model_validate(question)
        for question in questions
    ]
    question_rows: list[dict] = []
    for retrieval_mode, retriever in retrievers.items():
        for question in validated_questions:
            question_rows.append(evaluate_question_with_retriever(question, retrieval_mode, retriever, top_k=top_k))

    mode_rows = aggregate_retrieval_metrics_by_mode(question_rows)
    mode_scenario_rows = aggregate_retrieval_metrics_by_mode_and_scenario(question_rows)

    metrics_by_question_path = output_dir / "retrieval_metrics_by_question.csv"
    metrics_by_mode_path = output_dir / "retrieval_metrics_by_mode.csv"
    metrics_by_mode_and_scenario_path = output_dir / "retrieval_metrics_by_mode_and_scenario.csv"
    predictions_path = output_dir / "retrieval_predictions.json"
    report_path = output_dir / "retrieval_evaluation_report.md"

    write_csv_rows(metrics_by_question_path, serialize_rows_for_csv(question_rows), QUESTION_FIELDNAMES)
    write_csv_rows(metrics_by_mode_path, mode_rows, AGGREGATE_FIELDNAMES)
    write_csv_rows(metrics_by_mode_and_scenario_path, mode_scenario_rows, AGGREGATE_SCENARIO_FIELDNAMES)
    write_json(predictions_path, question_rows)
    report_text = build_retrieval_evaluation_report(
        question_rows=question_rows,
        mode_rows=mode_rows,
        mode_scenario_rows=mode_scenario_rows,
        eval_path=eval_path,
        modes=list(retrievers.keys()),
        top_k=top_k,
        limit=limit,
    )
    ensure_parent_dir(report_path)
    report_path.write_text(report_text, encoding="utf-8")
    return RetrievalEvaluationRunResult(
        metrics_by_question_path=metrics_by_question_path,
        metrics_by_mode_path=metrics_by_mode_path,
        metrics_by_mode_and_scenario_path=metrics_by_mode_and_scenario_path,
        predictions_path=predictions_path,
        report_path=report_path,
    )


def aggregate_retrieval_metrics_by_mode(question_rows: Sequence[dict]) -> list[dict]:
    """按 retrieval_mode 聚合 question-level 检索指标。"""
    modes = sorted({str(row.get("retrieval_mode", "")) for row in question_rows})
    return [aggregate_group([row for row in question_rows if row.get("retrieval_mode") == mode], {"retrieval_mode": mode}) for mode in modes]


def aggregate_retrieval_metrics_by_mode_and_scenario(question_rows: Sequence[dict]) -> list[dict]:
    """按 retrieval_mode + scenario 聚合 question-level 检索指标。"""
    keys = sorted({(str(row.get("retrieval_mode", "")), str(row.get("scenario", ""))) for row in question_rows})
    return [
        aggregate_group(
            [row for row in question_rows if row.get("retrieval_mode") == mode and row.get("scenario") == scenario],
            {"retrieval_mode": mode, "scenario": scenario},
        )
        for mode, scenario in keys
    ]


def aggregate_group(rows: Sequence[dict], dimensions: dict) -> dict:
    """聚合一个 mode 或 mode+scenario 分组。"""
    evaluated_rows = [row for row in rows if row.get("is_evaluated") and not str(row.get("error", "")).strip()]
    latency_rows = [row for row in rows if not str(row.get("error", "")).strip()]
    aggregated = {
        **dimensions,
        "question_count": len(rows),
        "evaluated_question_count": len(evaluated_rows),
        "skipped_out_of_scope_count": sum(1 for row in rows if row.get("skipped_out_of_scope")),
        "error_count": sum(1 for row in rows if str(row.get("error", "")).strip()),
        "top1_hit_rate": average_metric(evaluated_rows, "top1_hit"),
        "recall_at_3": average_metric(evaluated_rows, "recall_at_3"),
        "recall_at_5": average_metric(evaluated_rows, "recall_at_5"),
        "recall_at_10": average_metric(evaluated_rows, "recall_at_10"),
        "mean_mrr": average_metric(evaluated_rows, "mrr"),
        "mean_gold_coverage_at_5": average_metric(evaluated_rows, "gold_coverage_at_5"),
        "average_retrieval_latency_ms": average_metric(latency_rows, "retrieval_latency_ms"),
    }
    return aggregated


def average_metric(rows: Sequence[dict], key: str) -> float:
    """安全计算数值字段平均值。"""
    values = [float(row.get(key, 0.0) or 0.0) for row in rows if row.get(key, "") != ""]
    if not values:
        return 0.0
    return sum(values) / len(values)


def build_retrieval_evaluation_report(
    question_rows: Sequence[dict],
    mode_rows: Sequence[dict],
    mode_scenario_rows: Sequence[dict],
    eval_path: Path | None,
    modes: Sequence[str],
    top_k: int,
    limit: int | None = None,
) -> str:
    """生成中文 retrieval-only evaluation Markdown 报告。"""
    total_questions = len({row.get("question_id") for row in question_rows})
    evaluated_questions = len({row.get("question_id") for row in question_rows if row.get("is_evaluated")})
    skipped_questions = len({row.get("question_id") for row in question_rows if row.get("skipped_out_of_scope")})
    lines = [
        "# Retrieval-only Evaluation 报告",
        "",
        "## 基本信息",
        "",
        f"- Evaluation set 路径：`{eval_path or '未提供'}`",
        f"- 总问题数：{total_questions}",
        f"- 参与检索召回计算的问题数：{evaluated_questions}",
        f"- 跳过的超出范围问题数量：{skipped_questions}",
        f"- 检索模式列表：{', '.join(modes)}",
        f"- top-k：{top_k}",
        "- 本流程不调用 LLM，只评估检索器返回的民法典法条编号。",
    ]
    if limit is not None:
        lines.append(f"- 本次使用 `--limit {limit}`，属于小样本结果，不代表最终完整表现。")
    lines.extend(
        [
            "",
            "## 总体指标对比",
            "",
            markdown_table(mode_rows),
            "",
            "## Mode + Scenario 指标",
            "",
            markdown_table(mode_scenario_rows),
            "",
            "## 各模式表现较好的问题示例",
            "",
            format_examples(question_rows, good=True),
            "",
            "## 各模式表现较差的问题示例",
            "",
            format_examples(question_rows, good=False),
            "",
            "## Hybrid 结论",
            "",
            build_hybrid_conclusion(mode_rows),
            "",
            "## 当前限制说明",
            "",
            "- 超出范围或 gold_articles 为空的问题不参与 top1、recall 和 MRR 的分母，但会保留在 question-level 输出中。",
            "- 本报告只衡量检索法条编号与 gold_articles 的匹配，不代表生成回答质量或正式法律正确性。",
            "- BM25 与 hybrid 仍可能受词面噪声、RRF 参数和 gold label 覆盖范围影响，结论应谨慎解读。",
        ]
    )
    return "\n".join(lines) + "\n"


def build_hybrid_conclusion(mode_rows: Sequence[dict]) -> str:
    """根据 mode-level 指标生成谨慎 hybrid 结论。"""
    rows = {row.get("retrieval_mode"): row for row in mode_rows}
    hybrid = rows.get("hybrid")
    if not hybrid:
        return "本次未包含 hybrid 模式，无法判断 hybrid 是否优于 dense 或 BM25。"
    comparisons = []
    for baseline in ["dense", "bm25"]:
        row = rows.get(baseline)
        if not row:
            continue
        if float(hybrid.get("recall_at_5", 0.0)) > float(row.get("recall_at_5", 0.0)):
            comparisons.append(f"hybrid 的 recall@5 高于 {baseline}")
        elif float(hybrid.get("recall_at_5", 0.0)) < float(row.get("recall_at_5", 0.0)):
            comparisons.append(f"hybrid 的 recall@5 低于 {baseline}")
        else:
            comparisons.append(f"hybrid 的 recall@5 与 {baseline} 持平")
    if not comparisons:
        return "本次缺少 dense / BM25 基线，无法做横向判断。"
    return "；".join(comparisons) + "。该结论仅基于当前 evaluation set 的检索指标，不应夸大为生成回答质量结论。"


def format_examples(question_rows: Sequence[dict], good: bool) -> str:
    """选择并格式化表现好或差的示例问题。"""
    evaluated = [row for row in question_rows if row.get("is_evaluated") and not str(row.get("error", "")).strip()]
    if good:
        selected = [row for row in evaluated if float(row.get("recall_at_5", 0.0) or 0.0) >= 1.0][:5]
        empty_text = "未发现 recall@5 为 1.0 的问题示例。"
    else:
        selected = [row for row in evaluated if float(row.get("recall_at_5", 0.0) or 0.0) == 0.0][:5]
        empty_text = "未发现 recall@5 为 0.0 的问题示例。"
    if not selected:
        return empty_text
    lines = []
    for row in selected:
        lines.append(
            f"- `{row['retrieval_mode']}` / {row['question_id']} / {row['scenario']}："
            f"{row['question']}；gold={row['gold_articles']}；retrieved={row['retrieved_articles'][:5]}"
        )
    return "\n".join(lines)


def markdown_table(rows: Sequence[dict]) -> str:
    """将字典行渲染为 Markdown 表格。"""
    if not rows:
        return "_无数据。_"
    headers = list(rows[0].keys())
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(format_cell(row.get(header, "")) for header in headers) + " |")
    return "\n".join(lines)


def format_cell(value: object) -> str:
    """格式化 Markdown 表格单元格。"""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value).replace("\n", " ")


def write_csv_rows(path: Path, rows: Sequence[dict], fieldnames: Sequence[str]) -> None:
    """按固定列写出 CSV。"""
    ensure_parent_dir(path)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def serialize_rows_for_csv(rows: Sequence[dict]) -> list[dict]:
    """将列表字段转换为 JSON 字符串，便于写入 CSV。"""
    serialized = []
    for row in rows:
        new_row = dict(row)
        for key in ["gold_articles", "retrieved_articles"]:
            new_row[key] = json.dumps(new_row.get(key, []), ensure_ascii=False)
        serialized.append(new_row)
    return serialized
