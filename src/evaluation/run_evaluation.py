"""民法典 RAG 策略的批量 evaluation runner。

本模块在 evaluation question set 上运行一个或多个策略，计算确定性指标，并写出 CSV/JSON
结果文件供后续分析。单条样本或单个模型调用失败会被记录到结果中，不会中断整个批次。
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from src.evaluation.metrics import average, compute_answer_metrics, compute_retrieval_metrics
from src.evaluation.report_generator import aggregate_metrics_by_scenario, aggregate_metrics_by_strategy_and_scenario
from src.schemas import EvaluationQuestion
from src.utils.io import ensure_parent_dir, write_json


METRIC_COLUMNS = [
    "top1_article_hit",
    "top3_article_recall",
    "top5_article_recall",
    "cited_article_accuracy",
    "hallucinated_article_rate",
    "format_completeness",
    "answer_check_passed",
    "answer_warning_count",
    "invalid_citation_count",
    "unsupported_citation_count",
    "latency_ms",
]


@dataclass
class EvaluationRunResult:
    """一次 evaluation run 生成的文件路径。"""

    predictions_path: Path
    metrics_by_question_path: Path
    metrics_by_strategy_path: Path
    metrics_by_scenario_path: Path
    metrics_by_strategy_and_scenario_path: Path


def load_eval_questions(path: Path, limit: int | None = None) -> list[EvaluationQuestion]:
    """从 JSON 文件加载并校验 evaluation questions。

    参数：
        path: evaluation question JSON list 文件路径。
        limit: 可选的问题数量上限，用于低成本调试。

    返回：
        已校验的 evaluation question 对象列表。
    """
    records = json.loads(path.read_text(encoding="utf-8"))
    selected_records = records[:limit] if limit else records
    return [EvaluationQuestion.model_validate(record) for record in selected_records]


def run_evaluation(
    questions: Sequence[dict | EvaluationQuestion],
    strategies: Mapping[str, object],
    output_dir: Path,
    top_k: int = 5,
    retrieval_mode: str = "dense",
) -> EvaluationRunResult:
    """对所有问题运行所有策略，并写出 evaluation 结果文件。

    参数：
        questions: evaluation question 字典或已校验对象。
        strategies: 策略名称到具备 ``run`` 方法对象的映射。
        output_dir: predictions 和指标 CSV 文件输出目录。
        top_k: 传给策略的检索深度。

    返回：
        生成的 prediction 文件和指标文件路径。

    说明：
        单个策略运行异常会被捕获并写入 prediction 文件和指标行，从而允许批量 evaluation 继续。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    validated_questions = [
        question if isinstance(question, EvaluationQuestion) else EvaluationQuestion.model_validate(question)
        for question in questions
    ]

    prediction_records: list[dict] = []
    metric_rows: list[dict] = []
    for question in validated_questions:
        for strategy_name, strategy in strategies.items():
            prediction_record, metric_row = evaluate_one_question_strategy(
                question=question,
                strategy_name=strategy_name,
                strategy=strategy,
                top_k=top_k,
                retrieval_mode=retrieval_mode,
            )
            prediction_records.append(prediction_record)
            metric_rows.append(metric_row)

    predictions_path = output_dir / "predictions.json"
    metrics_by_question_path = output_dir / "metrics_by_question.csv"
    metrics_by_strategy_path = output_dir / "metrics_by_strategy.csv"
    metrics_by_scenario_path = output_dir / "metrics_by_scenario.csv"
    metrics_by_strategy_and_scenario_path = output_dir / "metrics_by_strategy_and_scenario.csv"
    write_json(predictions_path, prediction_records)
    write_metric_rows(metrics_by_question_path, metric_rows)
    write_metric_rows(metrics_by_strategy_path, aggregate_metrics_by_strategy(metric_rows))
    write_metric_rows(metrics_by_scenario_path, aggregate_metrics_by_scenario(metric_rows))
    write_metric_rows(metrics_by_strategy_and_scenario_path, aggregate_metrics_by_strategy_and_scenario(metric_rows))
    return EvaluationRunResult(
        predictions_path=predictions_path,
        metrics_by_question_path=metrics_by_question_path,
        metrics_by_strategy_path=metrics_by_strategy_path,
        metrics_by_scenario_path=metrics_by_scenario_path,
        metrics_by_strategy_and_scenario_path=metrics_by_strategy_and_scenario_path,
    )


def evaluate_one_question_strategy(question: EvaluationQuestion, strategy_name: str, strategy: object, top_k: int, retrieval_mode: str = "dense") -> tuple[dict, dict]:
    """在一个问题上运行一个策略，并计算对应指标行。"""
    try:
        answer = strategy.run(question.question, top_k=top_k)
        retrieved_articles = getattr(answer, "retrieved_articles", [])
        answer_text = getattr(answer, "answer_text", "")
        retrieval_metrics = compute_retrieval_metrics(retrieved_articles, question.gold_articles)
        answer_metrics = compute_answer_metrics(answer_text, retrieved_articles)
        latency_ms = getattr(answer, "latency_ms", None) or 0.0
        if hasattr(answer, "metadata"):
            answer.metadata["retrieval_mode"] = retrieval_mode
        else:
            setattr(answer, "metadata", {"retrieval_mode": retrieval_mode})
        answer_check = getattr(answer, "answer_check", None)
        check_metrics = extract_answer_check_metrics(answer_check)
        prediction_record = {
            "question_id": question.question_id,
            "question": question.question,
            "scenario": question.scenario,
            "strategy": strategy_name,
            "retrieval_mode": retrieval_mode,
            "answer": answer.model_dump(mode="json") if hasattr(answer, "model_dump") else answer.__dict__,
            "error": None,
        }
        metric_row = {
            "question_id": question.question_id,
            "scenario": question.scenario,
            "strategy": strategy_name,
            "retrieval_mode": retrieval_mode,
            **retrieval_metrics,
            **answer_metrics,
            **check_metrics,
            "latency_ms": latency_ms,
            "error": "",
        }
    except Exception as exc:
        prediction_record = {
            "question_id": question.question_id,
            "question": question.question,
            "scenario": question.scenario,
            "strategy": strategy_name,
            "retrieval_mode": retrieval_mode,
            "answer": None,
            "error": str(exc),
        }
        metric_row = {
            "question_id": question.question_id,
            "scenario": question.scenario,
            "strategy": strategy_name,
            "retrieval_mode": retrieval_mode,
            **{metric_name: 0.0 for metric_name in METRIC_COLUMNS},
            "error": str(exc),
        }
    return prediction_record, metric_row


def extract_answer_check_metrics(answer_check: object | None) -> dict:
    """从回答自检结果中提取 evaluation CSV 使用的稳定字段。"""
    if answer_check is None:
        return {
            "answer_check_passed": 0.0,
            "answer_warning_count": 0,
            "invalid_citation_count": 0,
            "unsupported_citation_count": 0,
        }
    if hasattr(answer_check, "model_dump"):
        check_data = answer_check.model_dump(mode="json")
    elif isinstance(answer_check, dict):
        check_data = answer_check
    else:
        check_data = getattr(answer_check, "__dict__", {})
    citation_data = check_data.get("citation_verification") or {}
    return {
        "answer_check_passed": 1.0 if check_data.get("passed") else 0.0,
        "answer_warning_count": int(check_data.get("warning_count", 0) or 0),
        "invalid_citation_count": int(citation_data.get("invalid_citation_count", 0) or 0),
        "unsupported_citation_count": int(citation_data.get("unsupported_citation_count", 0) or 0),
    }


def aggregate_metrics_by_strategy(metric_rows: Sequence[dict]) -> list[dict]:
    """将逐问题指标聚合为每个策略一行。"""
    strategy_names = sorted({row["strategy"] for row in metric_rows})
    aggregated_rows: list[dict] = []
    for strategy_name in strategy_names:
        rows_for_strategy = [row for row in metric_rows if row["strategy"] == strategy_name]
        aggregated_row = {
            "strategy": strategy_name,
            "question_count": len(rows_for_strategy),
        }
        for metric_name in METRIC_COLUMNS:
            aggregated_row[metric_name] = average(float(row.get(metric_name, 0.0) or 0.0) for row in rows_for_strategy)
        aggregated_rows.append(aggregated_row)
    return aggregated_rows


def write_metric_rows(path: Path, rows: Sequence[dict]) -> None:
    """按稳定列顺序将指标行写为 CSV。"""
    ensure_parent_dir(path)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row.keys()))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
