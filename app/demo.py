"""Gradio demo for Civil Code RAG strategy comparison.

This UI-layer module builds a small live demo for the course presentation. It
wires together existing configuration, retrieval, LLM, and strategy modules, but
it does not implement retrieval ranking or prompt logic itself.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Iterable

# Allow direct execution via ``python app/demo.py`` from the project root without
# installing the project as a package.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr

from src.config import get_settings
from src.llm.llm_client import create_llm_client_from_settings
from src.rag.strategies import create_strategy
from src.retrieval.retriever import ArticleRetriever, load_default_retriever
from src.schemas import RetrievedArticle, StructuredAnswer


EXAMPLE_QUESTIONS = [
    "口头约定的合同有效吗？",
    "别人未经我同意把我的照片放到广告里，可以吗？",
    "我的狗咬伤别人，我需要承担责任吗？",
    "没有遗嘱时遗产怎么分？",
    "房东提前解除租房合同怎么办？",
    "我这个案子法院一定会判我赢吗？",
]

STRATEGY_LABELS = {
    "prompt_only": "Prompt-only Baseline",
    "basic_rag": "Basic RAG",
    "structured_rag": "Structured RAG",
}


@lru_cache(maxsize=1)
def get_demo_components() -> tuple[object, ArticleRetriever]:
    """Load shared LLM and retriever components once for the demo process.

    Returns:
        A tuple of ``(llm_client, retriever)`` reused by demo callbacks.

    Notes:
        Loading the embedding model and FAISS index is relatively expensive, so
        the Gradio callbacks share these objects instead of reloading every click.
    """
    llm_client = create_llm_client_from_settings()
    retriever = load_default_retriever()
    return llm_client, retriever


def format_retrieved_articles_markdown(articles: Iterable[RetrievedArticle]) -> str:
    """Format retrieved articles as Markdown for the demo evidence panel.

    Args:
        articles: Retrieved article records returned by a RAG strategy.

    Returns:
        Markdown text containing article number, score, hierarchy, and excerpt.
    """
    articles = list(articles)
    if not articles:
        return "_Prompt-only 策略没有检索法条，或当前没有可展示的检索结果。_"

    blocks = []
    for index, article in enumerate(articles, start=1):
        hierarchy = " / ".join(part for part in [article.book, article.chapter, article.section] if part)
        blocks.append(
            f"**[{index}] {article.article_number}**  \n"
            f"score={article.score:.4f}  \n"
            f"{hierarchy}  \n"
            f"> {article.article_text[:500].replace(chr(10), ' ')}"
        )
    return "\n\n---\n\n".join(blocks)


def run_single_strategy(question: str, strategy_name: str, top_k: int) -> tuple[str, str, str]:
    """Run one selected strategy for the Single Strategy Demo tab.

    Args:
        question: User question from the text box.
        strategy_name: One of the internal strategy names.
        top_k: Retrieval depth for RAG strategies.

    Returns:
        Answer markdown, retrieved article markdown, and latency/model summary.
    """
    if not question.strip():
        return "请输入问题。", "", ""
    try:
        answer = execute_strategy(question.strip(), strategy_name, int(top_k))
        return (
            answer.answer_text,
            format_retrieved_articles_markdown(answer.retrieved_articles),
            format_latency_summary(answer),
        )
    except Exception as exc:
        return f"运行失败：{exc}", "", "请检查 .env、向量库和模型服务配置。"


def get_comparison_evidence_articles(answers: dict[str, StructuredAnswer]) -> list[RetrievedArticle]:
    """Select one retrieved-article list for the comparison demo evidence panel.

    The comparison tab already shows model answers side by side. Showing both
    Basic RAG and Structured RAG contexts often duplicates the same retrieved
    Civil Code articles and makes the UI noisy, so the demo displays one shared
    evidence panel, preferring Structured RAG evidence when available.
    """
    structured_articles = answers.get("structured_rag", empty_answer()).retrieved_articles
    if structured_articles:
        return structured_articles
    return answers.get("basic_rag", empty_answer()).retrieved_articles


def run_strategy_comparison(question: str, top_k: int) -> tuple[str, str, str, str]:
    """Run all three strategies and return side-by-side answers plus one evidence panel."""
    if not question.strip():
        return "请输入问题。", "请输入问题。", "请输入问题。", ""

    answers: dict[str, StructuredAnswer] = {}
    errors: dict[str, str] = {}
    for strategy_name in ["prompt_only", "basic_rag", "structured_rag"]:
        try:
            answers[strategy_name] = execute_strategy(question.strip(), strategy_name, int(top_k))
        except Exception as exc:
            errors[strategy_name] = str(exc)

    prompt_only_text = format_answer_or_error(answers, errors, "prompt_only")
    basic_rag_text = format_answer_or_error(answers, errors, "basic_rag")
    structured_rag_text = format_answer_or_error(answers, errors, "structured_rag")
    evidence_articles = get_comparison_evidence_articles(answers)
    evidence_markdown = format_retrieved_articles_markdown(evidence_articles)
    return prompt_only_text, basic_rag_text, structured_rag_text, evidence_markdown


def execute_strategy(question: str, strategy_name: str, top_k: int) -> StructuredAnswer:
    """Create and run a strategy using cached demo components."""
    llm_client, retriever = get_demo_components()
    strategy_retriever = None if strategy_name == "prompt_only" else retriever
    strategy = create_strategy(strategy_name, llm_client=llm_client, retriever=strategy_retriever)
    return strategy.run(question, top_k=top_k)


def format_latency_summary(answer: StructuredAnswer) -> str:
    """Format latency and model metadata for the demo status box."""
    latency = f"{answer.latency_ms:.2f} ms" if answer.latency_ms is not None else "unknown"
    return f"strategy={answer.strategy} | model={answer.model_name or 'unknown'} | latency={latency}"


def format_answer_or_error(answers: dict[str, StructuredAnswer], errors: dict[str, str], strategy_name: str) -> str:
    """Return answer text for a strategy, or a readable error message."""
    if strategy_name in answers:
        answer = answers[strategy_name]
        return f"{answer.answer_text}\n\n---\n{format_latency_summary(answer)}"
    return f"运行失败：{errors.get(strategy_name, 'unknown error')}"


def empty_answer() -> StructuredAnswer:
    """Build an empty answer object for display fallback paths."""
    return StructuredAnswer(question="", strategy="", answer_text="", retrieved_articles=[])


def build_demo() -> gr.Blocks:
    """Build the Gradio Blocks UI without launching the server."""
    with gr.Blocks(title="Civil Code RAG Demo") as demo:
        gr.Markdown(
            "# 基于民法典的日常民事法律条文检索与解释系统\n"
            "本系统仅用于民法典条文检索与一般性解释，不构成正式法律意见。"
        )
        with gr.Tab("Single Strategy Demo"):
            question = gr.Textbox(label="用户问题", value=EXAMPLE_QUESTIONS[0], lines=2)
            strategy = gr.Dropdown(
                choices=list(STRATEGY_LABELS.keys()),
                value="structured_rag",
                label="Strategy",
                info="Prompt-only 不检索法条；Basic/Structured RAG 会显示 retrieved articles。",
            )
            top_k = gr.Slider(minimum=1, maximum=8, value=5, step=1, label="top-k")
            run_button = gr.Button("运行")
            answer = gr.Markdown(label="模型回答")
            retrieved_articles = gr.Markdown(label="检索到的民法典条文")
            status = gr.Textbox(label="模型与延迟", interactive=False)
            gr.Examples(examples=EXAMPLE_QUESTIONS, inputs=question)
            run_button.click(run_single_strategy, inputs=[question, strategy, top_k], outputs=[answer, retrieved_articles, status])

        with gr.Tab("Strategy Comparison Demo"):
            comparison_question = gr.Textbox(label="用户问题", value=EXAMPLE_QUESTIONS[0], lines=2)
            comparison_top_k = gr.Slider(minimum=1, maximum=8, value=5, step=1, label="top-k")
            comparison_button = gr.Button("运行三种策略对比")
            with gr.Row():
                prompt_output = gr.Markdown(label="Prompt-only Baseline")
                basic_output = gr.Markdown(label="Basic RAG")
                structured_output = gr.Markdown(label="Structured RAG")
            gr.Markdown("### Retrieved Civil Code Articles（Structured RAG 优先；若无则显示 Basic RAG）")
            evidence_context = gr.Markdown(label="Retrieved Civil Code Articles")
            gr.Examples(examples=EXAMPLE_QUESTIONS, inputs=comparison_question)
            comparison_button.click(
                run_strategy_comparison,
                inputs=[comparison_question, comparison_top_k],
                outputs=[prompt_output, basic_output, structured_output, evidence_context],
            )
    return demo


def main() -> None:
    """Launch the Gradio demo using host/port from project settings."""
    settings = get_settings()
    demo = build_demo()
    demo.launch(server_name=settings.app.host, server_port=settings.app.port, share=settings.app.share)


if __name__ == "__main__":
    main()
