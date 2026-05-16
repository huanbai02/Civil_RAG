"""测试 hybrid retrieval 参数消融脚本的纯数据处理逻辑。"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "07_run_hybrid_ablation.py"
SPEC = importlib.util.spec_from_file_location("hybrid_ablation_script", SCRIPT_PATH)
assert SPEC is not None
assert SPEC.loader is not None
hybrid_ablation = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = hybrid_ablation
SPEC.loader.exec_module(hybrid_ablation)


def test_attach_config_to_mode_rows_adds_required_parameter_columns():
    """总体指标行应补充 run_id 对应的 hybrid 参数，并保留核心 retrieval 指标。"""
    configs = [hybrid_ablation.HybridAblationConfig("baseline", 20, 20, 60)]
    mode_rows = [
        {
            "retrieval_mode": "baseline",
            "evaluated_question_count": 10,
            "top1_hit_rate": 0.3,
            "recall_at_3": 0.4,
            "recall_at_5": 0.5,
            "recall_at_10": 0.6,
            "mean_mrr": 0.35,
            "mean_gold_coverage_at_5": 0.5,
            "average_retrieval_latency_ms": 12.5,
        }
    ]

    rows = hybrid_ablation.attach_config_to_mode_rows(mode_rows, configs)

    assert rows == [
        {
            "run_id": "baseline",
            "dense_candidate_k": 20,
            "bm25_candidate_k": 20,
            "rrf_k": 60,
            "evaluated_question_count": 10,
            "top1_hit_rate": 0.3,
            "recall_at_3": 0.4,
            "recall_at_5": 0.5,
            "recall_at_10": 0.6,
            "mean_mrr": 0.35,
            "mean_gold_coverage_at_5": 0.5,
            "average_retrieval_latency_ms": 12.5,
        }
    ]


def test_select_best_overall_row_prefers_recall_then_mrr_then_latency():
    """最优组合选择应优先比较 recall@5，再比较 recall@10、MRR 和延迟。"""
    rows = [
        {"run_id": "a", "recall_at_5": 0.5, "recall_at_10": 0.7, "mean_mrr": 0.4, "average_retrieval_latency_ms": 5.0},
        {"run_id": "b", "recall_at_5": 0.5, "recall_at_10": 0.8, "mean_mrr": 0.3, "average_retrieval_latency_ms": 4.0},
        {"run_id": "c", "recall_at_5": 0.4, "recall_at_10": 0.9, "mean_mrr": 0.9, "average_retrieval_latency_ms": 1.0},
    ]

    best = hybrid_ablation.select_best_overall_row(rows)

    assert best["run_id"] == "b"


def test_build_hybrid_ablation_report_contains_required_chinese_sections():
    """Markdown 报告应包含任务要求的中文章节和不调用 LLM 说明。"""
    result_rows = [
        {
            "run_id": "baseline_d20_b20_rrf60",
            "dense_candidate_k": 20,
            "bm25_candidate_k": 20,
            "rrf_k": 60,
            "evaluated_question_count": 20,
            "top1_hit_rate": 0.3,
            "recall_at_3": 0.4,
            "recall_at_5": 0.5,
            "recall_at_10": 0.6,
            "mean_mrr": 0.35,
            "mean_gold_coverage_at_5": 0.5,
            "average_retrieval_latency_ms": 10.0,
        },
        {
            "run_id": "dense50_b20_rrf60",
            "dense_candidate_k": 50,
            "bm25_candidate_k": 20,
            "rrf_k": 60,
            "evaluated_question_count": 20,
            "top1_hit_rate": 0.3,
            "recall_at_3": 0.4,
            "recall_at_5": 0.51,
            "recall_at_10": 0.61,
            "mean_mrr": 0.36,
            "mean_gold_coverage_at_5": 0.51,
            "average_retrieval_latency_ms": 14.0,
        },
    ]
    scenario_rows = [
        {
            "run_id": "dense50_b20_rrf60",
            "dense_candidate_k": 50,
            "bm25_candidate_k": 20,
            "rrf_k": 60,
            "scenario": "租赁合同",
            "evaluated_question_count": 3,
            "recall_at_5": 0.33,
            "recall_at_10": 0.66,
            "mean_mrr": 0.2,
        }
    ]

    report = hybrid_ablation.build_hybrid_ablation_report(
        result_rows=result_rows,
        scenario_rows=scenario_rows,
        eval_path=Path("data/evaluation/eval_questions.json"),
        top_k=10,
        limit=None,
    )

    assert "# Hybrid Retrieval 参数消融实验报告" in report
    assert "## 1. 实验目的" in report
    assert "## 3. 总体指标对比" in report
    assert "## 4. 租赁和买卖合同场景对比" in report
    assert "## 6. 是否建议修改默认 hybrid 参数" in report
    assert "不调用 LLM" in report
    assert "reranker" in report
