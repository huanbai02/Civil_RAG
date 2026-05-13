"""批量 evaluation 命令行入口。

脚本加载 evaluation question set，构造指定 RAG 策略并批量运行，默认只运行少量样本，
避免开发检查时产生过多 LLM 调用。运行结果会写入 predictions 和指标 CSV 文件。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 支持在项目根目录直接运行 `python scripts/04_run_evaluation.py`，无需先安装为 Python 包。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_settings
from src.evaluation.run_evaluation import load_eval_questions, run_evaluation
from src.llm.llm_client import create_llm_client_from_settings
from src.rag.strategies import create_strategy
from src.retrieval.retriever import load_default_retriever


DEFAULT_STRATEGIES = ["prompt_only", "basic_rag", "structured_rag"]


def build_arg_parser() -> argparse.ArgumentParser:
    """创建批量 evaluation 脚本的命令行参数。"""
    parser = argparse.ArgumentParser(description="运行民法典 RAG 策略批量评估。")
    parser.add_argument("--questions", type=Path, default=None, help="evaluation question JSON 文件路径。")
    parser.add_argument("--output-dir", type=Path, default=None, help="评估结果输出目录。")
    parser.add_argument("--strategies", nargs="+", default=DEFAULT_STRATEGIES, help="需要评估的策略列表。")
    parser.add_argument("--limit", type=int, default=3, help="开发检查时限制问题数量。")
    parser.add_argument("--retrieval-mode", choices=["dense", "bm25", "hybrid"], default=None, help="检索模式：dense、bm25 或 hybrid。")
    parser.add_argument("--top-k", type=int, default=None, help="检索法条数量。")
    return parser


def main() -> None:
    """构造策略、运行批量评估，并打印生成的结果文件路径。"""
    args = build_arg_parser().parse_args()
    settings = get_settings()
    question_path = args.questions or settings.resolve_path("data/evaluation/eval_questions_sample.json")
    output_dir = args.output_dir or settings.resolve_path(settings.evaluation.output_dir)
    top_k = args.top_k or settings.retrieval.top_k
    retrieval_mode = args.retrieval_mode or settings.retrieval.mode

    questions = load_eval_questions(question_path, limit=args.limit)
    llm_client = create_llm_client_from_settings()
    retriever = None
    if any(strategy_name != "prompt_only" for strategy_name in args.strategies):
        retriever = load_default_retriever(retrieval_mode=retrieval_mode)
    strategies = {
        strategy_name: create_strategy(strategy_name, llm_client=llm_client, retriever=retriever)
        for strategy_name in args.strategies
    }

    result = run_evaluation(
        questions=questions,
        strategies=strategies,
        output_dir=output_dir,
        top_k=top_k,
        retrieval_mode=retrieval_mode,
    )
    print(f"预测结果文件={result.predictions_path}")
    print(f"逐问题指标文件={result.metrics_by_question_path}")
    print(f"按策略汇总指标文件={result.metrics_by_strategy_path}")
    print(f"按场景汇总指标文件={result.metrics_by_scenario_path}")
    print(f"按策略和场景汇总指标文件={result.metrics_by_strategy_and_scenario_path}")
    print(f"检索模式={retrieval_mode}")


if __name__ == "__main__":
    main()
