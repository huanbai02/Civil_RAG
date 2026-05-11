"""测试 evaluation 聚合指标和 Markdown 报告生成。"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.evaluation.report_generator import (
    EvaluationOutputMissingError,
    aggregate_metrics_by_scenario,
    aggregate_metrics_by_strategy_and_scenario,
    generate_evaluation_report,
    load_evaluation_outputs,
)


def _metric_rows() -> list[dict]:
    """构造覆盖成功、warning 和 error 的最小指标行。"""
    return [
        {
            "question_id": "q001",
            "scenario": "合同",
            "strategy": "structured_rag",
            "top1_article_hit": "1.0",
            "top3_article_recall": "1.0",
            "top5_article_recall": "1.0",
            "cited_article_accuracy": "1.0",
            "hallucinated_article_rate": "0.0",
            "invalid_citation_count": "0",
            "unsupported_citation_count": "0",
            "answer_check_passed": "1.0",
            "answer_warning_count": "0",
            "disclaimer_inclusion": "1.0",
            "format_completeness": "1.0",
            "latency_ms": "10.0",
            "error": "",
        },
        {
            "question_id": "q002",
            "scenario": "合同",
            "strategy": "basic_rag",
            "top1_article_hit": "0.0",
            "top3_article_recall": "0.5",
            "top5_article_recall": "0.5",
            "cited_article_accuracy": "0.0",
            "hallucinated_article_rate": "1.0",
            "invalid_citation_count": "1",
            "unsupported_citation_count": "2",
            "answer_check_passed": "0.0",
            "answer_warning_count": "3",
            "disclaimer_inclusion": "0.0",
            "format_completeness": "0.5",
            "latency_ms": "20.0",
            "error": "",
        },
        {
            "question_id": "q003",
            "scenario": "侵权",
            "strategy": "structured_rag",
            "top1_article_hit": "0.0",
            "top3_article_recall": "0.0",
            "top5_article_recall": "0.0",
            "cited_article_accuracy": "0.0",
            "hallucinated_article_rate": "0.0",
            "invalid_citation_count": "0",
            "unsupported_citation_count": "0",
            "answer_check_passed": "0.0",
            "answer_warning_count": "0",
            "disclaimer_inclusion": "0.0",
            "format_completeness": "0.0",
            "latency_ms": "0.0",
            "error": "模型服务不可用",
        },
    ]


def _write_csv(path: Path, rows: list[dict]) -> None:
    """写出测试用 CSV 文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row.keys()))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_outputs(output_dir: Path) -> None:
    """写出报告生成器所需的最小 evaluation 输出。"""
    rows = _metric_rows()
    _write_csv(output_dir / "metrics_by_question.csv", rows)
    _write_csv(output_dir / "metrics_by_strategy.csv", [rows[0], rows[1]])
    predictions = [
        {
            "question_id": "q001",
            "question": "口头合同有效吗？",
            "scenario": "合同",
            "strategy": "structured_rag",
            "answer": {
                "answer_text": "【相关民法典条文】第四百六十九条\n【免责声明】不构成正式法律意见。",
                "answer_check": {"passed": True, "warnings": [], "warning_count": 0},
            },
            "error": None,
        },
        {
            "question_id": "q002",
            "question": "合同怎么履行？",
            "scenario": "合同",
            "strategy": "basic_rag",
            "answer": {
                "answer_text": "依据第二千零一条处理。",
                "answer_check": {
                    "passed": False,
                    "warnings": ["回答引用了民法典中不存在的法条：第二千零一条"],
                    "warning_count": 1,
                },
            },
            "error": None,
        },
        {
            "question_id": "q003",
            "question": "侵权责任怎么判断？",
            "scenario": "侵权",
            "strategy": "structured_rag",
            "answer": None,
            "error": "模型服务不可用",
        },
    ]
    (output_dir / "predictions.json").write_text(json.dumps(predictions, ensure_ascii=False), encoding="utf-8")


def test_aggregate_metrics_by_scenario_counts_success_and_errors():
    """scenario-level 聚合应统计样本数、成功数、错误数和平均指标。"""
    rows = aggregate_metrics_by_scenario(_metric_rows())
    contract_row = next(row for row in rows if row["scenario"] == "合同")
    tort_row = next(row for row in rows if row["scenario"] == "侵权")

    assert contract_row["question_count"] == 2
    assert contract_row["success_count"] == 2
    assert contract_row["error_count"] == 0
    assert contract_row["top1_article_hit_rate"] == 0.5
    assert contract_row["invalid_citation_count"] == 1.0
    assert contract_row["unsupported_citation_count"] == 2.0
    assert contract_row["answer_check_pass_rate"] == 0.5
    assert contract_row["average_warning_count"] == 1.5
    assert tort_row["success_count"] == 0
    assert tort_row["error_count"] == 1


def test_aggregate_metrics_by_strategy_and_scenario_groups_both_dimensions():
    """strategy + scenario 聚合应同时按策略和场景分组。"""
    rows = aggregate_metrics_by_strategy_and_scenario(_metric_rows())

    keys = {(row["strategy"], row["scenario"]) for row in rows}
    assert ("structured_rag", "合同") in keys
    assert ("basic_rag", "合同") in keys
    basic_contract = next(row for row in rows if row["strategy"] == "basic_rag" and row["scenario"] == "合同")
    assert basic_contract["question_count"] == 1
    assert basic_contract["answer_check_pass_rate"] == 0.0
    assert basic_contract["average_latency_ms"] == 20.0


def test_generate_evaluation_report_contains_chinese_sections(tmp_path: Path):
    """报告生成器应基于 mock 输出生成包含必要中文章节的 Markdown。"""
    _write_outputs(tmp_path)

    report_path = generate_evaluation_report(
        output_dir=tmp_path,
        eval_set_path=Path("data/evaluation/eval_questions_sample.json"),
        strategies=["basic_rag", "structured_rag"],
        top_k=5,
    )
    report_text = report_path.read_text(encoding="utf-8")

    assert report_path.name == "evaluation_report.md"
    assert "# Civil_RAG Evaluation 报告" in report_text
    assert "## 总体策略对比" in report_text
    assert "## Scenario-level 指标" in report_text
    assert "## Strategy + Scenario 指标" in report_text
    assert "## Invalid citation 案例" in report_text
    assert "## 项目边界说明" in report_text
    assert "不构成正式法律意见" in report_text
    assert "模型服务不可用" in report_text


def test_load_evaluation_outputs_reports_clear_error_when_files_missing(tmp_path: Path):
    """缺少必要 evaluation 输出文件时，应抛出包含文件名的清晰错误。"""
    with pytest.raises(EvaluationOutputMissingError, match="predictions.json"):
        load_evaluation_outputs(tmp_path)


def test_error_rows_do_not_break_report_generation(tmp_path: Path):
    """包含 error rows 的 evaluation 输出仍应生成报告。"""
    _write_outputs(tmp_path)

    report_path = generate_evaluation_report(output_dir=tmp_path)
    report_text = report_path.read_text(encoding="utf-8")

    assert "典型失败案例" in report_text
    assert "模型服务不可用" in report_text
