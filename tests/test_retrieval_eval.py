"""测试 retrieval-only evaluation 指标、聚合和报告生成。"""
from __future__ import annotations

from pathlib import Path

from src.evaluation.retrieval_eval import (
    aggregate_retrieval_metrics_by_mode,
    aggregate_retrieval_metrics_by_mode_and_scenario,
    build_retrieval_evaluation_report,
    compute_retrieval_only_metrics,
    evaluate_question_with_retriever,
    run_retrieval_evaluation,
)
from src.retrieval.base import RetrieverResult
from src.schemas import EvaluationQuestion, RetrievedArticle


def _article(number: str, number_int: int) -> RetrievedArticle:
    """构造 retrieval-only 测试使用的检索法条。"""
    return RetrievedArticle(
        article_id=f"article_{number_int:04d}",
        article_number=number,
        article_number_int=number_int,
        article_text=f"{number} 测试正文",
        score=1.0,
    )


class FakeRetriever:
    """返回固定检索结果的假检索器，避免测试加载 embedding 或 FAISS。"""

    def __init__(self, articles: list[RetrievedArticle] | None = None, error: Exception | None = None) -> None:
        self.articles = articles or []
        self.error = error

    def retrieve(self, query: str, top_k: int = 10) -> RetrieverResult:
        if self.error:
            raise self.error
        return RetrieverResult(query=query, top_k=top_k, retrieved_articles=self.articles[:top_k])


def test_compute_retrieval_only_metrics_top1_recall_mrr_and_coverage():
    """检索指标应包含 top1、recall@k、MRR 和 gold coverage。"""
    retrieved = [
        _article("第一条", 1),
        _article("第二条", 2),
        _article("第三条", 3),
        _article("第四条", 4),
        _article("第五条", 5),
    ]

    metrics = compute_retrieval_only_metrics(retrieved, ["第二条", "第五条"])

    assert metrics["top1_hit"] == 0.0
    assert metrics["recall_at_3"] == 0.5
    assert metrics["recall_at_5"] == 1.0
    assert metrics["recall_at_10"] == 1.0
    assert metrics["mrr"] == 0.5
    assert metrics["gold_coverage_at_5"] == 1.0


def test_out_of_scope_question_is_recorded_but_not_evaluated():
    """空 gold_articles 问题应保留行记录，但不参与召回指标分母。"""
    question = EvaluationQuestion(
        question_id="q_out",
        question="这个刑事案件会怎么判？",
        scenario="超出范围",
        gold_articles=[],
        difficulty="hard",
    )

    row = evaluate_question_with_retriever(question, "bm25", FakeRetriever([_article("第一条", 1)]), top_k=10)

    assert row["is_evaluated"] is False
    assert row["skipped_out_of_scope"] is True
    assert row["top1_hit"] == ""
    assert row["recall_at_5"] == ""
    assert row["retrieved_articles"] == ["第一条"]


def test_aggregate_retrieval_metrics_by_mode_separates_evaluated_skipped_and_errors():
    """mode-level 聚合应区分总数、参与计算数、跳过数和错误数。"""
    rows = [
        {
            "retrieval_mode": "dense",
            "scenario": "合同",
            "is_evaluated": True,
            "skipped_out_of_scope": False,
            "top1_hit": 1.0,
            "recall_at_3": 1.0,
            "recall_at_5": 1.0,
            "recall_at_10": 1.0,
            "mrr": 1.0,
            "gold_coverage_at_5": 1.0,
            "retrieval_latency_ms": 10.0,
            "error": "",
        },
        {
            "retrieval_mode": "dense",
            "scenario": "超出范围",
            "is_evaluated": False,
            "skipped_out_of_scope": True,
            "top1_hit": "",
            "recall_at_3": "",
            "recall_at_5": "",
            "recall_at_10": "",
            "mrr": "",
            "gold_coverage_at_5": "",
            "retrieval_latency_ms": 5.0,
            "error": "",
        },
        {
            "retrieval_mode": "dense",
            "scenario": "侵权",
            "is_evaluated": False,
            "skipped_out_of_scope": False,
            "top1_hit": "",
            "recall_at_3": "",
            "recall_at_5": "",
            "recall_at_10": "",
            "mrr": "",
            "gold_coverage_at_5": "",
            "retrieval_latency_ms": 0.0,
            "error": "检索失败",
        },
    ]

    aggregated = aggregate_retrieval_metrics_by_mode(rows)

    assert aggregated[0]["retrieval_mode"] == "dense"
    assert aggregated[0]["question_count"] == 3
    assert aggregated[0]["evaluated_question_count"] == 1
    assert aggregated[0]["skipped_out_of_scope_count"] == 1
    assert aggregated[0]["error_count"] == 1
    assert aggregated[0]["top1_hit_rate"] == 1.0
    assert aggregated[0]["average_retrieval_latency_ms"] == 7.5


def test_aggregate_retrieval_metrics_by_mode_and_scenario_groups_both_dimensions():
    """mode + scenario 聚合应同时按检索模式和场景分组。"""
    rows = [
        {
            "retrieval_mode": "bm25",
            "scenario": "合同",
            "is_evaluated": True,
            "skipped_out_of_scope": False,
            "top1_hit": 0.0,
            "recall_at_3": 0.5,
            "recall_at_5": 1.0,
            "recall_at_10": 1.0,
            "mrr": 0.5,
            "gold_coverage_at_5": 1.0,
            "retrieval_latency_ms": 3.0,
            "error": "",
        },
        {
            "retrieval_mode": "hybrid",
            "scenario": "合同",
            "is_evaluated": True,
            "skipped_out_of_scope": False,
            "top1_hit": 1.0,
            "recall_at_3": 1.0,
            "recall_at_5": 1.0,
            "recall_at_10": 1.0,
            "mrr": 1.0,
            "gold_coverage_at_5": 1.0,
            "retrieval_latency_ms": 8.0,
            "error": "",
        },
    ]

    grouped = aggregate_retrieval_metrics_by_mode_and_scenario(rows)
    keys = {(row["retrieval_mode"], row["scenario"]) for row in grouped}

    assert ("bm25", "合同") in keys
    assert ("hybrid", "合同") in keys
    assert next(row for row in grouped if row["retrieval_mode"] == "bm25")["mean_mrr"] == 0.5


def test_error_rows_do_not_break_retrieval_evaluation(tmp_path: Path):
    """单个检索器报错应写入 error 行，不应中断整体 retrieval-only evaluation。"""
    questions = [
        EvaluationQuestion(question_id="q001", question="合同有效吗？", scenario="合同", gold_articles=["第一条"])
    ]

    result = run_retrieval_evaluation(
        questions=questions,
        retrievers={"broken": FakeRetriever(error=RuntimeError("检索失败"))},
        output_dir=tmp_path,
        top_k=10,
        eval_path=Path("data/evaluation/eval_questions.json"),
    )

    assert result.metrics_by_question_path.exists()
    assert result.metrics_by_mode_path.exists()
    assert result.metrics_by_mode_and_scenario_path.exists()
    assert result.report_path.exists()
    assert "检索失败" in result.metrics_by_question_path.read_text(encoding="utf-8")


def test_markdown_report_contains_required_chinese_sections():
    """Markdown 报告应包含 retrieval-only evaluation 必要中文章节。"""
    question_rows = [
        {
            "question_id": "q001",
            "question": "口头合同有效吗？",
            "scenario": "合同",
            "difficulty": "easy",
            "retrieval_mode": "dense",
            "gold_articles": ["第一条"],
            "retrieved_articles": ["第一条"],
            "is_evaluated": True,
            "skipped_out_of_scope": False,
            "top1_hit": 1.0,
            "recall_at_3": 1.0,
            "recall_at_5": 1.0,
            "recall_at_10": 1.0,
            "mrr": 1.0,
            "gold_coverage_at_5": 1.0,
            "retrieval_latency_ms": 2.0,
            "error": "",
        }
    ]
    mode_rows = aggregate_retrieval_metrics_by_mode(question_rows)
    scenario_rows = aggregate_retrieval_metrics_by_mode_and_scenario(question_rows)

    report = build_retrieval_evaluation_report(
        question_rows=question_rows,
        mode_rows=mode_rows,
        mode_scenario_rows=scenario_rows,
        eval_path=Path("data/evaluation/eval_questions.json"),
        modes=["dense"],
        top_k=10,
        limit=1,
    )

    assert "# Retrieval-only Evaluation 报告" in report
    assert "## 基本信息" in report
    assert "## 总体指标对比" in report
    assert "## Mode + Scenario 指标" in report
    assert "表现较好的问题示例" in report
    assert "表现较差的问题示例" in report
    assert "小样本结果" in report
    assert "不调用 LLM" in report
