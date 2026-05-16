"""Retrieval-only evaluation 命令行入口。

本脚本只运行检索器并计算法条召回指标，不调用 LLM，不生成回答。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 支持在项目根目录直接运行 `python scripts/06_run_retrieval_evaluation.py`。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_settings
from src.evaluation.retrieval_eval import load_retrieval_eval_questions, run_retrieval_evaluation
from src.retrieval.retriever import load_default_retriever


VALID_RETRIEVAL_MODES = ["dense", "bm25", "hybrid"]


def build_arg_parser() -> argparse.ArgumentParser:
    """创建 retrieval-only evaluation 脚本参数。"""
    parser = argparse.ArgumentParser(description="运行不调用 LLM 的民法典检索专项评估。")
    parser.add_argument("--eval-path", type=Path, required=True, help="evaluation question JSON 文件路径。")
    parser.add_argument("--modes", nargs="+", choices=VALID_RETRIEVAL_MODES, required=True, help="需要比较的检索模式。")
    parser.add_argument("--top-k", type=int, default=10, help="每个问题检索的法条数量。")
    parser.add_argument("--limit", type=int, default=None, help="可选小样本数量限制，用于快速调试。")
    parser.add_argument("--output-dir", type=Path, default=None, help="输出目录，默认使用配置中的 evaluation output_dir。")
    return parser


def main() -> None:
    """加载检索器、运行 retrieval-only evaluation，并打印输出路径。"""
    args = build_arg_parser().parse_args()
    settings = get_settings()
    output_dir = args.output_dir or settings.resolve_path(settings.evaluation.output_dir)
    questions = load_retrieval_eval_questions(args.eval_path, limit=args.limit)
    retrievers = {mode: load_default_retriever(retrieval_mode=mode) for mode in args.modes}
    result = run_retrieval_evaluation(
        questions=questions,
        retrievers=retrievers,
        output_dir=output_dir,
        top_k=args.top_k,
        eval_path=args.eval_path,
        limit=args.limit,
    )
    print(f"逐问题检索指标文件={result.metrics_by_question_path}")
    print(f"按模式汇总指标文件={result.metrics_by_mode_path}")
    print(f"按模式和场景汇总指标文件={result.metrics_by_mode_and_scenario_path}")
    print(f"检索预测文件={result.predictions_path}")
    print(f"检索评估报告={result.report_path}")
    print(f"检索模式={','.join(args.modes)}")
    print(f"top-k={args.top_k}")
    if args.limit is not None:
        print(f"limit={args.limit}")


if __name__ == "__main__":
    main()
