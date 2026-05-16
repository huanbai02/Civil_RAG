"""轻量 reranker retrieval-only evaluation 入口。

本脚本只在实验流程中使用 hybrid retrieval 生成候选，并对候选法条做 reranking。
脚本不调用生成 LLM、不修改 eval_questions.json、不修改 prompt，也不把 reranker 接入主 RAG 流程。
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol, Sequence

# 支持在项目根目录直接运行 `python scripts/08_run_reranker_evaluation.py`。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_settings
from src.evaluation.retrieval_eval import (
    aggregate_retrieval_metrics_by_mode,
    aggregate_retrieval_metrics_by_mode_and_scenario,
    load_retrieval_eval_questions,
    markdown_table,
    run_retrieval_evaluation,
    write_csv_rows,
)
from src.retrieval.base import RetrieverResult
from src.retrieval.hybrid_retriever import HybridArticleRetriever
from src.retrieval.reranker import LexicalReranker, NoOpReranker, RerankedArticle, RerankerProtocol
from src.retrieval.retriever import load_default_retriever
from src.schemas import EvaluationQuestion, RetrievedArticle


class RetrieverProtocol(Protocol):
    """实验脚本需要的最小检索器接口。"""

    def retrieve(self, query: str, top_k: int = 10) -> RetrieverResult:
        """返回统一 RetrieverResult。"""
        ...


@dataclass(frozen=True)
class RerankerExperimentConfig:
    """一次 reranker 可行性实验的配置。"""

    run_id: str
    candidate_k: int
    reranker_type: str
    use_reranker: bool


@dataclass(frozen=True)
class RerankerExperimentRunResult:
    """reranker 实验输出文件路径。"""

    results_path: Path
    scenario_path: Path
    report_path: Path
    raw_metrics_by_question_path: Path
    raw_predictions_path: Path


DEFAULT_EXPERIMENT_CONFIGS = [
    RerankerExperimentConfig("hybrid_baseline", candidate_k=20, reranker_type="none", use_reranker=False),
    RerankerExperimentConfig("hybrid_candidate20_lexical_rerank", candidate_k=20, reranker_type="lexical", use_reranker=True),
    RerankerExperimentConfig("hybrid_candidate30_lexical_rerank", candidate_k=30, reranker_type="lexical", use_reranker=True),
]

RESULT_FIELDNAMES = [
    "run_id",
    "candidate_k",
    "reranker_type",
    "top1_hit_rate",
    "recall_at_3",
    "recall_at_5",
    "recall_at_10",
    "mean_mrr",
    "mean_gold_coverage_at_5",
    "average_retrieval_latency_ms",
    "error_count",
]

SCENARIO_FIELDNAMES = [
    "run_id",
    "scenario",
    "candidate_k",
    "reranker_type",
    "evaluated_question_count",
    "recall_at_5",
    "recall_at_10",
    "mean_mrr",
]


class RerankedRetriever:
    """实验用二阶段检索器：先召回候选，再用 reranker 重排。

    该类仅在 scripts/08_run_reranker_evaluation.py 中使用，不接入 demo 或主 RAG 流程。
    """

    def __init__(
        self,
        base_retriever: RetrieverProtocol,
        reranker: RerankerProtocol,
        run_id: str,
        candidate_k: int,
        reranker_type: str,
    ) -> None:
        self.base_retriever = base_retriever
        self.reranker = reranker
        self.run_id = run_id
        self.candidate_k = candidate_k
        self.reranker_type = reranker_type

    def retrieve(self, query: str, top_k: int = 10) -> RetrieverResult:
        """取 candidate_k 个 hybrid 候选，重排后返回最终 top-k。"""
        candidate_result = self.base_retriever.retrieve(query, top_k=max(top_k, self.candidate_k))
        candidates = list(candidate_result.retrieved_articles)[: self.candidate_k]
        reranked_items = self.reranker.rerank(candidate_result.query, candidates)
        reranked_articles = [self._attach_rerank_metadata(item) for item in reranked_items[:top_k]]
        return RetrieverResult(query=candidate_result.query, top_k=top_k, retrieved_articles=reranked_articles)

    def _attach_rerank_metadata(self, item: RerankedArticle) -> RetrievedArticle:
        """把 reranker 分数与原始排名写入 metadata，便于后续审计。"""
        metadata = dict(item.article.metadata)
        metadata["reranker_type"] = self.reranker_type
        metadata["reranker_run_id"] = self.run_id
        metadata["rerank_score"] = item.rerank_score
        metadata["original_rank"] = item.original_rank
        return item.article.model_copy(update={"score": item.rerank_score, "metadata": metadata})


def build_arg_parser() -> argparse.ArgumentParser:
    """创建 reranker 实验脚本参数。"""
    parser = argparse.ArgumentParser(description="运行不调用生成 LLM 的 reranker retrieval-only 实验。")
    parser.add_argument("--eval-path", type=Path, required=True, help="evaluation question JSON 文件路径。")
    parser.add_argument("--candidate-k", type=int, default=None, help="只运行指定 candidate_k 的 lexical reranker 组合。")
    parser.add_argument("--top-k", type=int, default=10, help="每个问题最终返回的法条数量。")
    parser.add_argument("--limit", type=int, default=None, help="可选小样本数量限制，用于快速调试。")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="输出目录，默认写入 outputs/evaluation_results/reranker_experiment/。",
    )
    return parser


def select_experiment_configs(candidate_k: int | None) -> list[RerankerExperimentConfig]:
    """根据 CLI 参数选择需要运行的实验组合。"""
    if candidate_k is None:
        return list(DEFAULT_EXPERIMENT_CONFIGS)
    return [
        RerankerExperimentConfig("hybrid_baseline", candidate_k=20, reranker_type="none", use_reranker=False),
        RerankerExperimentConfig(
            f"hybrid_candidate{candidate_k}_lexical_rerank",
            candidate_k=candidate_k,
            reranker_type="lexical",
            use_reranker=True,
        ),
    ]


def build_experiment_retrievers(configs: Sequence[RerankerExperimentConfig]) -> dict[str, object]:
    """构造 baseline hybrid 和 lexical reranker 实验检索器。"""
    dense_retriever = load_default_retriever(retrieval_mode="dense")
    bm25_retriever = load_default_retriever(retrieval_mode="bm25")
    retrievers: dict[str, object] = {}
    for config in configs:
        hybrid = HybridArticleRetriever(
            dense_retriever=dense_retriever,
            bm25_retriever=bm25_retriever,
            dense_candidate_k=20,
            bm25_candidate_k=20,
            rrf_k=60,
        )
        if not config.use_reranker:
            retrievers[config.run_id] = hybrid
            continue
        reranker = LexicalReranker() if config.reranker_type == "lexical" else NoOpReranker()
        retrievers[config.run_id] = RerankedRetriever(
            base_retriever=hybrid,
            reranker=reranker,
            run_id=config.run_id,
            candidate_k=config.candidate_k,
            reranker_type=config.reranker_type,
        )
    return retrievers


def attach_config_to_result_rows(mode_rows: Sequence[dict], configs: Sequence[RerankerExperimentConfig]) -> list[dict]:
    """把 run_id 对应的 reranker 配置补充到总体聚合行。"""
    config_by_run_id = {config.run_id: config for config in configs}
    rows = []
    for row in mode_rows:
        config = config_by_run_id[str(row["retrieval_mode"])]
        rows.append(
            {
                "run_id": config.run_id,
                "candidate_k": config.candidate_k,
                "reranker_type": config.reranker_type,
                "top1_hit_rate": row["top1_hit_rate"],
                "recall_at_3": row["recall_at_3"],
                "recall_at_5": row["recall_at_5"],
                "recall_at_10": row["recall_at_10"],
                "mean_mrr": row["mean_mrr"],
                "mean_gold_coverage_at_5": row["mean_gold_coverage_at_5"],
                "average_retrieval_latency_ms": row["average_retrieval_latency_ms"],
                "error_count": row["error_count"],
            }
        )
    return rows


def attach_config_to_scenario_rows(scenario_rows: Sequence[dict], configs: Sequence[RerankerExperimentConfig]) -> list[dict]:
    """把 run_id 对应的 reranker 配置补充到场景聚合行。"""
    config_by_run_id = {config.run_id: config for config in configs}
    rows = []
    for row in scenario_rows:
        config = config_by_run_id[str(row["retrieval_mode"])]
        rows.append(
            {
                "run_id": config.run_id,
                "scenario": row["scenario"],
                "candidate_k": config.candidate_k,
                "reranker_type": config.reranker_type,
                "evaluated_question_count": row["evaluated_question_count"],
                "recall_at_5": row["recall_at_5"],
                "recall_at_10": row["recall_at_10"],
                "mean_mrr": row["mean_mrr"],
            }
        )
    return rows


def filter_focus_scenarios(rows: Sequence[dict]) -> list[dict]:
    """筛选买卖合同和租赁场景。"""
    return [row for row in rows if any(keyword in str(row.get("scenario", "")) for keyword in ["买卖", "租赁"])]


def select_best_result_row(rows: Sequence[dict]) -> dict:
    """按 Top1、Recall@5、MRR 和低延迟选择实验最优行。"""
    return max(
        rows,
        key=lambda row: (
            float(row["top1_hit_rate"]),
            float(row["recall_at_5"]),
            float(row["mean_mrr"]),
            -float(row["average_retrieval_latency_ms"]),
        ),
    )


def build_reranker_report(
    result_rows: Sequence[dict],
    scenario_rows: Sequence[dict],
    eval_path: Path,
    top_k: int,
    limit: int | None,
    cross_encoder_status: str,
) -> str:
    """生成中文 reranker retrieval-only 实验报告。"""
    baseline = next((row for row in result_rows if row["run_id"] == "hybrid_baseline"), result_rows[0])
    best = select_best_result_row(result_rows)
    focus_rows = filter_focus_scenarios(scenario_rows)
    top1_gain = float(best["top1_hit_rate"]) - float(baseline["top1_hit_rate"])
    recall5_gain = float(best["recall_at_5"]) - float(baseline["recall_at_5"])
    mrr_gain = float(best["mean_mrr"]) - float(baseline["mean_mrr"])
    should_integrate = best["run_id"] != "hybrid_baseline" and top1_gain > 0 and recall5_gain >= 0 and mrr_gain > 0
    integrate_advice = (
        "本轮 reranker 在 Top1、Recall@5 和 MRR 上同时不低于 baseline，可作为后续主流程接入候选，但仍不建议本阶段直接默认启用。"
        if should_integrate
        else "本轮结果不足以支持将 reranker 接入主流程或默认启用；应先保留为实验脚本。"
    )
    comparison_rows = []
    for row in result_rows:
        comparison_rows.append(
            {
                "run_id": row["run_id"],
                "top1_delta": float(row["top1_hit_rate"]) - float(baseline["top1_hit_rate"]),
                "recall_at_5_delta": float(row["recall_at_5"]) - float(baseline["recall_at_5"]),
                "mrr_delta": float(row["mean_mrr"]) - float(baseline["mean_mrr"]),
            }
        )

    lines = [
        "# 轻量 Reranker 可行性实验报告",
        "",
        "## 1. 实验目的",
        "",
        "本实验基于 retrieval-only evaluation，验证在 hybrid retrieval 候选结果上增加轻量 reranker 是否能改善排序质量，重点观察 Top1 Hit、Recall@5、MRR，以及买卖合同和租赁场景。",
        "",
        "## 2. 实验边界",
        "",
        "- 不调用生成 LLM。",
        "- 不做 LoRA、SFT、embedding fine-tuning 或 reranker fine-tuning。",
        "- 不修改 eval_questions.json。",
        "- 不修改核心 RAG prompt。",
        "- 不把 reranker 默认接入 demo 或主 RAG 流程。",
        "- 输出目录位于 outputs/ 下，不应加入 git。",
        "",
        "## 3. 对比组合",
        "",
        markdown_table(
            [
                {"run_id": row["run_id"], "candidate_k": row["candidate_k"], "reranker_type": row["reranker_type"]}
                for row in result_rows
            ]
        ),
        "",
        "## 4. 总体指标表",
        "",
        markdown_table(result_rows),
        "",
        "## 5. 买卖合同和租赁场景指标表",
        "",
        markdown_table(focus_rows) if focus_rows else "_未发现买卖合同或租赁场景分组。_",
        "",
        "## 6. 与 hybrid baseline 的对比",
        "",
        markdown_table(comparison_rows),
        "",
        "## 7. 是否建议将 reranker 接入主流程",
        "",
        integrate_advice,
        "",
        "## 8. 当前限制",
        "",
        f"- Evaluation set 路径：`{eval_path}`。",
        f"- 本次最终返回 top-k：{top_k}。",
        "- Lexical reranker 只利用词面重叠，不能理解复杂语义或事实适用边界。",
        "- 本实验只衡量法条编号召回与排序，不代表生成回答质量或正式法律正确性。",
        f"- CrossEncoder 状态：{cross_encoder_status}",
        "",
        "## 9. 后续是否需要 cross-encoder 或 reranker fine-tuning",
        "",
        "如果 lexical reranker 不能稳定提升 Top1、Recall@5 和 MRR，下一阶段可以考虑 cross-encoder reranker 的纯推理实验；只有在 cross-encoder 仍存在明确瓶颈且有足够标注数据时，才考虑 reranker fine-tuning。当前阶段不建议微调。",
    ]
    if limit is not None:
        lines.insert(5, f"本次使用 `--limit {limit}`，属于小样本调试结果，不应作为最终结论。")
    return "\n".join(lines) + "\n"


def write_reranker_outputs(output_dir: Path, result_rows: Sequence[dict], scenario_rows: Sequence[dict], report_text: str) -> tuple[Path, Path, Path]:
    """写出 reranker 实验要求的 CSV 和 Markdown 文件。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "reranker_results.csv"
    scenario_path = output_dir / "reranker_by_scenario.csv"
    report_path = output_dir / "reranker_report.md"
    write_csv_rows(results_path, result_rows, RESULT_FIELDNAMES)
    write_csv_rows(scenario_path, scenario_rows, SCENARIO_FIELDNAMES)
    report_path.write_text(report_text, encoding="utf-8")
    return results_path, scenario_path, report_path


def run_reranker_experiment(
    questions: Sequence[dict | EvaluationQuestion],
    retrievers: Mapping[str, object],
    configs: Sequence[RerankerExperimentConfig],
    output_dir: Path,
    top_k: int,
    eval_path: Path,
    limit: int | None,
    cross_encoder_status: str,
) -> RerankerExperimentRunResult:
    """运行 reranker retrieval-only evaluation 并生成要求的报告文件。"""
    raw_result = run_retrieval_evaluation(
        questions=questions,
        retrievers=retrievers,
        output_dir=output_dir,
        top_k=top_k,
        eval_path=eval_path,
        limit=limit,
    )
    question_rows = json.loads(raw_result.predictions_path.read_text(encoding="utf-8"))
    mode_rows = aggregate_retrieval_metrics_by_mode(question_rows)
    mode_scenario_rows = aggregate_retrieval_metrics_by_mode_and_scenario(question_rows)
    result_rows = attach_config_to_result_rows(mode_rows, configs)
    scenario_rows = attach_config_to_scenario_rows(mode_scenario_rows, configs)
    report_text = build_reranker_report(result_rows, scenario_rows, eval_path, top_k, limit, cross_encoder_status)
    results_path, scenario_path, report_path = write_reranker_outputs(output_dir, result_rows, scenario_rows, report_text)
    return RerankerExperimentRunResult(
        results_path=results_path,
        scenario_path=scenario_path,
        report_path=report_path,
        raw_metrics_by_question_path=raw_result.metrics_by_question_path,
        raw_predictions_path=raw_result.predictions_path,
    )


def main() -> None:
    """运行 reranker 可行性实验并打印输出路径。"""
    args = build_arg_parser().parse_args()
    settings = get_settings()
    output_dir = args.output_dir or settings.resolve_path("outputs/evaluation_results/reranker_experiment")
    configs = select_experiment_configs(args.candidate_k)
    questions = load_retrieval_eval_questions(args.eval_path, limit=args.limit)
    retrievers = build_experiment_retrievers(configs)
    cross_encoder_status = "未启用；本阶段仅运行 NoOp baseline 与 LexicalReranker，避免下载或加载额外 reranker 模型。"
    result = run_reranker_experiment(
        questions=questions,
        retrievers=retrievers,
        configs=configs,
        output_dir=output_dir,
        top_k=args.top_k,
        eval_path=args.eval_path,
        limit=args.limit,
        cross_encoder_status=cross_encoder_status,
    )
    print(f"reranker 总体指标文件={result.results_path}")
    print(f"reranker 场景指标文件={result.scenario_path}")
    print(f"reranker 实验报告={result.report_path}")
    print(f"逐问题检索指标文件={result.raw_metrics_by_question_path}")
    print(f"检索预测文件={result.raw_predictions_path}")
    print("本脚本未创建 LLM client，未调用生成 LLM。")
    print(cross_encoder_status)


if __name__ == "__main__":
    main()
