"""Hybrid retrieval 参数消融实验入口。

本脚本只复用 retrieval-only evaluation，对 hybrid 检索的候选数量和 RRF 参数做小网格实验。
脚本不调用 LLM、不生成回答、不修改 evaluation set，也不引入 reranker 或微调流程。
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

# 支持在项目根目录直接运行 `python scripts/07_run_hybrid_ablation.py`。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_settings
from src.evaluation.retrieval_eval import (
    aggregate_retrieval_metrics_by_mode,
    aggregate_retrieval_metrics_by_mode_and_scenario,
    build_retrieval_evaluation_report,
    load_retrieval_eval_questions,
    markdown_table,
    run_retrieval_evaluation,
    write_csv_rows,
)
from src.retrieval.hybrid_retriever import HybridArticleRetriever
from src.retrieval.retriever import load_default_retriever


@dataclass(frozen=True)
class HybridAblationConfig:
    """一次 hybrid retrieval 消融实验的参数组合。"""

    run_id: str
    dense_candidate_k: int
    bm25_candidate_k: int
    rrf_k: int


ABLATION_CONFIGS = [
    HybridAblationConfig("baseline_d20_b20_rrf60", dense_candidate_k=20, bm25_candidate_k=20, rrf_k=60),
    HybridAblationConfig("dense50_b20_rrf60", dense_candidate_k=50, bm25_candidate_k=20, rrf_k=60),
    HybridAblationConfig("dense20_b50_rrf60", dense_candidate_k=20, bm25_candidate_k=50, rrf_k=60),
    HybridAblationConfig("dense50_b50_rrf60", dense_candidate_k=50, bm25_candidate_k=50, rrf_k=60),
    HybridAblationConfig("dense50_b20_rrf20", dense_candidate_k=50, bm25_candidate_k=20, rrf_k=20),
    HybridAblationConfig("dense50_b20_rrf100", dense_candidate_k=50, bm25_candidate_k=20, rrf_k=100),
]

RESULT_FIELDNAMES = [
    "run_id",
    "dense_candidate_k",
    "bm25_candidate_k",
    "rrf_k",
    "evaluated_question_count",
    "top1_hit_rate",
    "recall_at_3",
    "recall_at_5",
    "recall_at_10",
    "mean_mrr",
    "mean_gold_coverage_at_5",
    "average_retrieval_latency_ms",
]

SCENARIO_FIELDNAMES = [
    "run_id",
    "dense_candidate_k",
    "bm25_candidate_k",
    "rrf_k",
    "scenario",
    "evaluated_question_count",
    "recall_at_5",
    "recall_at_10",
    "mean_mrr",
]


def build_arg_parser() -> argparse.ArgumentParser:
    """创建 hybrid 参数消融脚本参数。"""
    parser = argparse.ArgumentParser(description="运行不调用 LLM 的 hybrid retrieval 参数消融实验。")
    parser.add_argument("--eval-path", type=Path, required=True, help="evaluation question JSON 文件路径。")
    parser.add_argument("--top-k", type=int, default=10, help="每个问题最终返回的法条数量。")
    parser.add_argument("--limit", type=int, default=None, help="可选小样本数量限制，用于快速调试。")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="输出目录，默认写入 outputs/evaluation_results/hybrid_ablation/。",
    )
    return parser


def build_hybrid_retrievers(configs: Sequence[HybridAblationConfig]) -> dict[str, HybridArticleRetriever]:
    """加载一次 dense 与 BM25 检索器，并按参数组合构造多个 hybrid 检索器。

    这里显式只加载检索器，不创建 LLM client；各 run_id 会作为 retrieval-only evaluation
    的 retrieval_mode 写入中间结果，便于复用现有聚合逻辑。
    """
    dense_retriever = load_default_retriever(retrieval_mode="dense")
    bm25_retriever = load_default_retriever(retrieval_mode="bm25")
    return {
        config.run_id: HybridArticleRetriever(
            dense_retriever=dense_retriever,
            bm25_retriever=bm25_retriever,
            dense_candidate_k=config.dense_candidate_k,
            bm25_candidate_k=config.bm25_candidate_k,
            rrf_k=config.rrf_k,
        )
        for config in configs
    }


def attach_config_to_mode_rows(mode_rows: Sequence[dict], configs: Sequence[HybridAblationConfig]) -> list[dict]:
    """把 run_id 对应的 hybrid 参数补充到总体聚合行。"""
    config_by_run_id = {config.run_id: config for config in configs}
    rows = []
    for row in mode_rows:
        config = config_by_run_id[str(row["retrieval_mode"])]
        rows.append(
            {
                "run_id": config.run_id,
                "dense_candidate_k": config.dense_candidate_k,
                "bm25_candidate_k": config.bm25_candidate_k,
                "rrf_k": config.rrf_k,
                "evaluated_question_count": row["evaluated_question_count"],
                "top1_hit_rate": row["top1_hit_rate"],
                "recall_at_3": row["recall_at_3"],
                "recall_at_5": row["recall_at_5"],
                "recall_at_10": row["recall_at_10"],
                "mean_mrr": row["mean_mrr"],
                "mean_gold_coverage_at_5": row["mean_gold_coverage_at_5"],
                "average_retrieval_latency_ms": row["average_retrieval_latency_ms"],
            }
        )
    return rows


def attach_config_to_scenario_rows(scenario_rows: Sequence[dict], configs: Sequence[HybridAblationConfig]) -> list[dict]:
    """把 run_id 对应的 hybrid 参数补充到 scenario 聚合行。"""
    config_by_run_id = {config.run_id: config for config in configs}
    rows = []
    for row in scenario_rows:
        config = config_by_run_id[str(row["retrieval_mode"])]
        rows.append(
            {
                "run_id": config.run_id,
                "dense_candidate_k": config.dense_candidate_k,
                "bm25_candidate_k": config.bm25_candidate_k,
                "rrf_k": config.rrf_k,
                "scenario": row["scenario"],
                "evaluated_question_count": row["evaluated_question_count"],
                "recall_at_5": row["recall_at_5"],
                "recall_at_10": row["recall_at_10"],
                "mean_mrr": row["mean_mrr"],
            }
        )
    return rows


def select_best_overall_row(rows: Sequence[dict]) -> dict:
    """按 recall@5、recall@10、MRR 依次选择总体最优组合。"""
    return max(
        rows,
        key=lambda row: (
            float(row["recall_at_5"]),
            float(row["recall_at_10"]),
            float(row["mean_mrr"]),
            -float(row["average_retrieval_latency_ms"]),
        ),
    )


def filter_focus_scenarios(rows: Sequence[dict]) -> list[dict]:
    """筛选本轮重点观察的租赁和买卖合同场景。"""
    focus_keywords = ["租赁", "买卖"]
    return [row for row in rows if any(keyword in str(row.get("scenario", "")) for keyword in focus_keywords)]


def build_hybrid_ablation_report(
    result_rows: Sequence[dict],
    scenario_rows: Sequence[dict],
    eval_path: Path,
    top_k: int,
    limit: int | None,
) -> str:
    """生成中文 hybrid 参数消融 Markdown 报告。"""
    best = select_best_overall_row(result_rows)
    baseline = next(row for row in result_rows if row["run_id"] == "baseline_d20_b20_rrf60")
    focus_rows = filter_focus_scenarios(scenario_rows)
    recall_gain = float(best["recall_at_5"]) - float(baseline["recall_at_5"])
    latency_gain = float(best["average_retrieval_latency_ms"]) - float(baseline["average_retrieval_latency_ms"])
    should_change_default = recall_gain >= 0.01 and latency_gain <= max(5.0, float(baseline["average_retrieval_latency_ms"]) * 0.5)
    if should_change_default:
        default_advice = f"建议后续将默认 hybrid 参数候选调整为 `{best['run_id']}`，但仍应先结合 demo 和更多样本复核。"
    elif recall_gain > 0:
        default_advice = "最优组合相对 baseline 只有小幅收益，或存在额外延迟成本；本阶段不建议直接修改默认 hybrid 参数。"
    else:
        default_advice = "本轮未观察到优于 baseline 的总体 recall@5 收益，不建议修改默认 hybrid 参数。"

    lines = [
        "# Hybrid Retrieval 参数消融实验报告",
        "",
        "## 1. 实验目的",
        "",
        "本实验基于 retrieval-only evaluation，对 hybrid retrieval 的 dense 候选数、BM25 候选数和 RRF 参数进行小规模消融。实验不调用 LLM，不使用 reranker，不做微调，也不修改 evaluation set。",
        "",
        "## 2. 参数组合",
        "",
        markdown_table(
            [
                {
                    "run_id": row["run_id"],
                    "dense_candidate_k": row["dense_candidate_k"],
                    "bm25_candidate_k": row["bm25_candidate_k"],
                    "rrf_k": row["rrf_k"],
                }
                for row in result_rows
            ]
        ),
        "",
        "## 3. 总体指标对比",
        "",
        markdown_table(result_rows),
        "",
        "## 4. 租赁和买卖合同场景对比",
        "",
        markdown_table(focus_rows) if focus_rows else "_未在 scenario 字段中发现包含“租赁”或“买卖”的分组。_",
        "",
        "## 5. 最优组合",
        "",
        f"- 按 recall@5、recall@10、mean_mrr、低延迟的优先级选择，本轮最优组合为 `{best['run_id']}`。",
        f"- 参数：dense_candidate_k={best['dense_candidate_k']}，bm25_candidate_k={best['bm25_candidate_k']}，rrf_k={best['rrf_k']}。",
        f"- 相对 baseline 的 recall@5 变化：{recall_gain:.4f}。",
        f"- 相对 baseline 的平均检索延迟变化：{latency_gain:.2f} ms。",
        "",
        "## 6. 是否建议修改默认 hybrid 参数",
        "",
        default_advice,
        "",
        "## 7. 当前限制",
        "",
        f"- Evaluation set 路径：`{eval_path}`。",
        f"- 本次最终返回 top-k：{top_k}。",
        "- 本实验只衡量 gold_articles 的法条编号召回，不代表生成回答质量或正式法律正确性。",
        "- 仅观察了少量参数组合，未覆盖权重融合、query expansion、reranker 等变量。",
        "- 输出目录位于 outputs/ 下，仅作为本地实验产物，不应加入 git。",
        "",
        "## 8. 后续是否需要 reranker 的判断",
        "",
        "如果租赁和买卖合同场景在扩大 dense/BM25 候选后仍没有明显改善，说明问题可能不只是候选池大小，而与候选排序、问题表述和法条语义相似度有关。下一阶段可以考虑轻量 reranker 实验，但应作为独立阶段进行，不应混入本轮参数消融结论。",
    ]
    if limit is not None:
        lines.insert(5, f"本次使用 `--limit {limit}`，属于小样本调试结果，不应作为最终结论。")
    return "\n".join(lines) + "\n"


def write_ablation_outputs(output_dir: Path, result_rows: Sequence[dict], scenario_rows: Sequence[dict], report_text: str) -> tuple[Path, Path, Path]:
    """写出 hybrid 消融实验要求的 CSV 和 Markdown 文件。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "hybrid_ablation_results.csv"
    scenario_path = output_dir / "hybrid_ablation_by_scenario.csv"
    report_path = output_dir / "hybrid_ablation_report.md"
    write_csv_rows(results_path, result_rows, RESULT_FIELDNAMES)
    write_csv_rows(scenario_path, scenario_rows, SCENARIO_FIELDNAMES)
    report_path.write_text(report_text, encoding="utf-8")
    return results_path, scenario_path, report_path


def main() -> None:
    """运行完整 hybrid 参数消融实验并打印输出路径。"""
    args = build_arg_parser().parse_args()
    settings = get_settings()
    output_dir = args.output_dir or settings.resolve_path("outputs/evaluation_results/hybrid_ablation")
    questions = load_retrieval_eval_questions(args.eval_path, limit=args.limit)
    retrievers = build_hybrid_retrievers(ABLATION_CONFIGS)
    run_result = run_retrieval_evaluation(
        questions=questions,
        retrievers=retrievers,
        output_dir=output_dir,
        top_k=args.top_k,
        eval_path=args.eval_path,
        limit=args.limit,
    )

    with run_result.predictions_path.open("r", encoding="utf-8") as file:
        import json

        question_rows = json.load(file)
    mode_rows = aggregate_retrieval_metrics_by_mode(question_rows)
    mode_scenario_rows = aggregate_retrieval_metrics_by_mode_and_scenario(question_rows)
    result_rows = attach_config_to_mode_rows(mode_rows, ABLATION_CONFIGS)
    scenario_rows = attach_config_to_scenario_rows(mode_scenario_rows, ABLATION_CONFIGS)
    report_text = build_hybrid_ablation_report(result_rows, scenario_rows, args.eval_path, args.top_k, args.limit)
    results_path, scenario_path, report_path = write_ablation_outputs(output_dir, result_rows, scenario_rows, report_text)

    print(f"hybrid 参数消融总体指标文件={results_path}")
    print(f"hybrid 参数消融场景指标文件={scenario_path}")
    print(f"hybrid 参数消融报告={report_path}")
    print(f"逐问题检索指标文件={run_result.metrics_by_question_path}")
    print(f"检索预测文件={run_result.predictions_path}")
    print("本脚本未创建 LLM client，未调用 LLM。")


if __name__ == "__main__":
    main()
