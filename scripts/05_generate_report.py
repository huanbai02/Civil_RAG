"""根据已有 evaluation 输出生成中文 Markdown 报告。

本脚本不运行模型，也不重新执行 evaluation；它只读取输出目录中的 predictions.json、
metrics_by_question.csv 和 metrics_by_strategy.csv，并生成聚合指标 CSV 与报告文件。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 支持在项目根目录直接运行 `python scripts/05_generate_report.py`，无需先安装为 Python 包。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_settings
from src.evaluation.report_generator import EvaluationOutputMissingError, generate_evaluation_report


def build_arg_parser() -> argparse.ArgumentParser:
    """创建报告生成脚本的命令行参数。"""
    parser = argparse.ArgumentParser(description="根据已有 evaluation 输出生成中文 Markdown 报告。")
    parser.add_argument("--output-dir", type=Path, default=None, help="evaluation 输出目录。")
    parser.add_argument("--questions", type=Path, default=None, help="evaluation question JSON 文件路径，仅用于报告说明。")
    parser.add_argument("--strategies", nargs="+", default=None, help="本次 evaluation 使用的策略列表，仅用于报告说明。")
    parser.add_argument("--top-k", type=int, default=None, help="本次 evaluation 使用的 top-k，仅用于报告说明。")
    return parser


def main() -> None:
    """读取已有 evaluation 输出并写出报告。"""
    args = build_arg_parser().parse_args()
    settings = get_settings()
    output_dir = args.output_dir or settings.resolve_path(settings.evaluation.output_dir)
    question_path = args.questions or settings.resolve_path("data/evaluation/eval_questions_sample.json")
    top_k = args.top_k or settings.retrieval.top_k
    try:
        report_path = generate_evaluation_report(
            output_dir=output_dir,
            eval_set_path=question_path,
            strategies=args.strategies,
            top_k=top_k,
        )
    except EvaluationOutputMissingError as exc:
        raise SystemExit(str(exc)) from exc

    print(f"Evaluation Markdown 报告={report_path}")
    print(f"Scenario-level 指标文件={output_dir / 'metrics_by_scenario.csv'}")
    print(f"Strategy + Scenario 指标文件={output_dir / 'metrics_by_strategy_and_scenario.csv'}")


if __name__ == "__main__":
    main()
