"""单条民法典问题运行入口。

脚本支持 prompt_only、basic_rag 和 structured_rag 三种策略。RAG 策略会加载
本地向量库，所有策略都会调用当前配置的 LLM client，并将结果打印到终端，
用于快速检查检索、生成和展示格式。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 支持在项目根目录直接运行 `python scripts/03_run_single_query.py`，无需先安装为 Python 包。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_settings
from src.llm.llm_client import create_llm_client_from_settings
from src.rag.strategies import create_strategy
from src.retrieval.retriever import load_default_retriever


VALID_STRATEGIES = ["prompt_only", "basic_rag", "structured_rag"]
VALID_RETRIEVAL_MODES = ["dense", "bm25", "hybrid"]


def build_arg_parser() -> argparse.ArgumentParser:
    """创建单条问题运行脚本的命令行参数。"""
    parser = argparse.ArgumentParser(description="使用指定策略运行一个民法典问题。")
    parser.add_argument("--question", type=str, required=True, help="需要回答的用户问题。")
    parser.add_argument(
        "--strategy",
        type=str,
        default="structured_rag",
        choices=VALID_STRATEGIES,
        help="要运行的策略名称。",
    )
    parser.add_argument("--top-k", type=int, default=None, help="覆盖配置中的检索法条数量。")
    parser.add_argument(
        "--retrieval-mode",
        type=str,
        default=None,
        choices=VALID_RETRIEVAL_MODES,
        help="检索模式：dense、bm25 或 hybrid。不传时使用配置默认值。",
    )
    parser.add_argument("--index", type=Path, default=None, help="可选的 FAISS index 路径。")
    parser.add_argument("--articles", type=Path, default=None, help="可选的向量库法条 JSON 路径。")
    parser.add_argument("--metadata", type=Path, default=None, help="可选的向量库元数据路径。")
    return parser


def main() -> None:
    """解析配置和组件，运行指定策略，并将结果打印到终端。"""
    args = build_arg_parser().parse_args()
    settings = get_settings()
    top_k = args.top_k or settings.retrieval.top_k
    retrieval_mode = args.retrieval_mode or settings.retrieval.mode
    llm_client = create_llm_client_from_settings()

    retriever = None
    if args.strategy != "prompt_only":
        retriever = load_default_retriever(
            index_path=args.index,
            articles_path=args.articles,
            metadata_path=args.metadata,
            retrieval_mode=retrieval_mode,
        )
    strategy = create_strategy(args.strategy, llm_client=llm_client, retriever=retriever)
    answer = strategy.run(args.question, top_k=top_k)
    answer.metadata["retrieval_mode"] = retrieval_mode

    print(f"问题={answer.question}")
    print(f"策略={answer.strategy}")
    print(f"检索模式={retrieval_mode}")
    print(f"模型={answer.model_name}")
    print(f"延迟毫秒={answer.latency_ms:.2f}" if answer.latency_ms is not None else "延迟毫秒=")
    print("\n=== 回答 ===")
    print(answer.answer_text)

    if answer.answer_check:
        print("\n=== 引用校验 / 回答自检 ===")
        citation_result = answer.answer_check.citation_verification
        print(
            "引用数量="
            f"{citation_result.citation_count}，"
            f"受支持={citation_result.supported_citation_count}，"
            f"未检索支持={citation_result.unsupported_citation_count}，"
            f"不存在={citation_result.invalid_citation_count}"
        )
        print(f"自检通过={answer.answer_check.passed}，warning 数量={answer.answer_check.warning_count}")
        if answer.answer_check.warnings:
            for warning in answer.answer_check.warnings:
                print(f"- {warning}")

    if answer.retrieved_articles:
        print("\n=== 检索到的民法典条文 ===")
        for index, article in enumerate(answer.retrieved_articles, start=1):
            print(f"[{index}] {article.article_number} 相关度分数={article.score:.4f} 来源={article.metadata.get('retrieval_source', retrieval_mode)} 编={article.book} 章={article.chapter}")
            print(article.article_text[:240].replace("\n", " "))
            print("-" * 80)


if __name__ == "__main__":
    main()
