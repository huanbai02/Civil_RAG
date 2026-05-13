"""Civil_RAG 的 Gradio 策略对比演示界面。

本模块只负责组装 demo 页面和回调函数，复用已有配置、检索、LLM 和 RAG 策略模块。
本模块不实现检索排序、prompt 构建或法律判断逻辑。
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Iterable

# 支持在项目根目录直接运行 `python app/demo.py`，无需先安装为 Python 包。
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
    "prompt_only": "Prompt-only 基线",
    "basic_rag": "Basic RAG",
    "structured_rag": "Structured RAG",
}


@lru_cache(maxsize=3)
def get_demo_components(retrieval_mode: str = "dense") -> tuple[object, ArticleRetriever]:
    """为 demo 进程加载并缓存共享的 LLM client 和检索器。

    返回：
        可复用的 ``(llm_client, retriever)`` 元组。

    说明：
        embedding 模型和 FAISS index 加载成本较高，因此 Gradio 回调共享同一组组件，
        避免每次点击按钮都重复初始化。
    """
    llm_client = create_llm_client_from_settings()
    retriever = load_default_retriever(retrieval_mode=retrieval_mode)
    return llm_client, retriever


def format_retrieved_articles_markdown(articles: Iterable[RetrievedArticle]) -> str:
    """将检索法条格式化为 demo 证据面板中的 Markdown 文本。

    参数：
        articles: RAG 策略返回的检索法条记录。

    返回：
        包含法条编号、相关度分数、层级位置和正文片段的 Markdown 文本。
    """
    articles = list(articles)
    if not articles:
        return "_Prompt-only 策略没有检索法条，或当前没有可展示的检索结果。_"

    blocks = []
    for index, article in enumerate(articles, start=1):
        hierarchy = " / ".join(part for part in [article.book, article.chapter, article.section] if part)
        blocks.append(
            f"**[{index}] {article.article_number}**  \n"
            f"相关度分数={article.score:.4f}  \n"
            f"{hierarchy}  \n"
            f"> {article.article_text[:500].replace(chr(10), ' ')}"
        )
    return "\n\n---\n\n".join(blocks)


def run_single_strategy(question: str, strategy_name: str, top_k: int, retrieval_mode: str) -> tuple[str, str, str, str]:
    """运行单个策略并返回回答、检索证据和状态信息。

    参数：
        question: 文本框中的用户问题。
        strategy_name: 内部策略名称。
        top_k: RAG 策略使用的检索深度。

    返回：
        回答 Markdown、检索法条 Markdown、模型与延迟摘要。
    """
    if not question.strip():
        return "请输入问题。", "", "", ""
    try:
        answer = execute_strategy(question.strip(), strategy_name, int(top_k), retrieval_mode)
        answer.metadata["retrieval_mode"] = retrieval_mode
        return (
            answer.answer_text,
            format_retrieved_articles_markdown(answer.retrieved_articles),
            format_answer_check_markdown(answer),
            format_latency_summary(answer),
        )
    except Exception as exc:
        return f"运行失败：{exc}", "", "", "请检查 .env、向量库和模型服务配置。"


def get_comparison_evidence_articles(answers: dict[str, StructuredAnswer]) -> list[RetrievedArticle]:
    """为策略对比页选择一组检索证据。

    对比页已经并排展示三种回答。如果同时展示 Basic RAG 和 Structured RAG 的检索上下文，
    页面通常会重复显示相同法条，因此这里只保留一组共享证据，并优先使用 Structured RAG。
    """
    structured_articles = answers.get("structured_rag", empty_answer()).retrieved_articles
    if structured_articles:
        return structured_articles
    return answers.get("basic_rag", empty_answer()).retrieved_articles


def run_strategy_comparison(question: str, top_k: int, retrieval_mode: str) -> tuple[str, str, str, str, str]:
    """运行三种策略，返回并排回答、自检摘要和一组共享检索证据。"""
    if not question.strip():
        return "请输入问题。", "请输入问题。", "请输入问题。", "", ""

    answers: dict[str, StructuredAnswer] = {}
    errors: dict[str, str] = {}
    for strategy_name in ["prompt_only", "basic_rag", "structured_rag"]:
        try:
            answers[strategy_name] = execute_strategy(question.strip(), strategy_name, int(top_k), retrieval_mode)
            answers[strategy_name].metadata["retrieval_mode"] = retrieval_mode
        except Exception as exc:
            errors[strategy_name] = str(exc)

    prompt_only_text = format_answer_or_error(answers, errors, "prompt_only")
    basic_rag_text = format_answer_or_error(answers, errors, "basic_rag")
    structured_rag_text = format_answer_or_error(answers, errors, "structured_rag")
    evidence_articles = get_comparison_evidence_articles(answers)
    evidence_markdown = format_retrieved_articles_markdown(evidence_articles)
    check_markdown = format_comparison_checks_markdown(answers, errors)
    return prompt_only_text, basic_rag_text, structured_rag_text, check_markdown, evidence_markdown


def execute_strategy(question: str, strategy_name: str, top_k: int, retrieval_mode: str = "dense") -> StructuredAnswer:
    """使用缓存组件创建并运行一个 RAG 策略。"""
    llm_client, retriever = get_demo_components(retrieval_mode)
    strategy_retriever = None if strategy_name == "prompt_only" else retriever
    strategy = create_strategy(strategy_name, llm_client=llm_client, retriever=strategy_retriever)
    return strategy.run(question, top_k=top_k)


def format_answer_check_markdown(answer: StructuredAnswer) -> str:
    """将引用校验和回答自检结果格式化为 demo 展示文本。"""
    if not answer.answer_check:
        return "_当前回答没有自检结果。_"
    check = answer.answer_check
    citation = check.citation_verification
    lines = [
        f"**自检通过：** {'是' if check.passed else '否'}  ",
        f"**引用数量：** {citation.citation_count}；"
        f"受支持 {citation.supported_citation_count}；"
        f"未检索支持 {citation.unsupported_citation_count}；"
        f"不存在 {citation.invalid_citation_count}  ",
    ]
    if citation.prompt_only_mode:
        lines.append("Prompt-only 没有检索上下文，因此只检查不存在的法条，不计算 unsupported citation。")
    if check.warnings:
        lines.append("\n**Warnings：**")
        lines.extend(f"- {warning}" for warning in check.warnings)
    else:
        lines.append("未发现格式或引用 warning。")
    return "\n".join(lines)


def format_comparison_checks_markdown(answers: dict[str, StructuredAnswer], errors: dict[str, str]) -> str:
    """格式化三策略对比页的自检摘要。"""
    blocks = []
    for strategy_name, label in STRATEGY_LABELS.items():
        if strategy_name in errors:
            blocks.append(f"### {label}\n运行失败：{errors[strategy_name]}")
        elif strategy_name in answers:
            blocks.append(f"### {label}\n{format_answer_check_markdown(answers[strategy_name])}")
        else:
            blocks.append(f"### {label}\n未运行。")
    return "\n\n---\n\n".join(blocks)


def format_latency_summary(answer: StructuredAnswer) -> str:
    """为 demo 状态栏格式化策略、模型和延迟信息。"""
    latency = f"{answer.latency_ms:.2f} ms" if answer.latency_ms is not None else "未知"
    return (
        f"策略={answer.strategy} | 检索模式={answer.metadata.get('retrieval_mode', 'dense')} | "
        f"模型={answer.model_name or '未知'} | 延迟={latency}"
    )


def format_answer_or_error(answers: dict[str, StructuredAnswer], errors: dict[str, str], strategy_name: str) -> str:
    """返回某个策略的回答；如果运行失败，则返回可读错误。"""
    if strategy_name in answers:
        answer = answers[strategy_name]
        return f"{answer.answer_text}\n\n---\n{format_latency_summary(answer)}"
    return f"运行失败：{errors.get(strategy_name, '未知错误')}"


def empty_answer() -> StructuredAnswer:
    """构造空回答对象，用于 demo 回退路径。"""
    return StructuredAnswer(question="", strategy="", answer_text="", retrieved_articles=[])


def build_demo() -> gr.Blocks:
    """构建 Gradio Blocks 页面，但不启动服务。"""
    with gr.Blocks(title="民法典 RAG 演示") as demo:
        gr.Markdown(
            "# 基于民法典的日常民事法律条文检索与解释系统\n\n"
            "本 demo 用于展示法条级知识库、向量检索和三种 RAG 策略的差异。"
            "系统只围绕《中华人民共和国民法典》提供一般性条文检索与解释，"
            "不构成正式法律意见，也不能替代律师判断。"
        )
        with gr.Tab("单策略问答"):
            question = gr.Textbox(label="用户问题", value=EXAMPLE_QUESTIONS[0], lines=2)
            strategy = gr.Dropdown(
                choices=list(STRATEGY_LABELS.keys()),
                value="structured_rag",
                label="策略",
                info="Prompt-only 不检索法条；Basic RAG 和 Structured RAG 会展示检索到的法条。",
            )
            retrieval_mode = gr.Dropdown(
                choices=["dense", "bm25", "hybrid"],
                value=get_settings().retrieval.mode,
                label="检索模式",
                info="dense 使用 embedding + FAISS；bm25 使用词面匹配；hybrid 使用 RRF 融合两路候选。",
            )
            top_k = gr.Slider(minimum=1, maximum=8, value=5, step=1, label="检索数量 top-k")
            run_button = gr.Button("运行")
            answer = gr.Markdown(label="模型回答")
            retrieved_articles = gr.Markdown(label="检索到的民法典条文")
            answer_check = gr.Markdown(label="引用校验 / 回答自检")
            status = gr.Textbox(label="模型与延迟", interactive=False)
            gr.Examples(examples=EXAMPLE_QUESTIONS, inputs=question)
            run_button.click(run_single_strategy, inputs=[question, strategy, top_k, retrieval_mode], outputs=[answer, retrieved_articles, answer_check, status])

        with gr.Tab("三策略对比"):
            comparison_question = gr.Textbox(label="用户问题", value=EXAMPLE_QUESTIONS[0], lines=2)
            comparison_retrieval_mode = gr.Dropdown(
                choices=["dense", "bm25", "hybrid"],
                value=get_settings().retrieval.mode,
                label="检索模式",
                info="对 Basic RAG 和 Structured RAG 生效；Prompt-only 不使用检索器。",
            )
            comparison_top_k = gr.Slider(minimum=1, maximum=8, value=5, step=1, label="检索数量 top-k")
            comparison_button = gr.Button("运行三种策略对比")
            with gr.Row():
                prompt_output = gr.Markdown(label="Prompt-only 基线")
                basic_output = gr.Markdown(label="Basic RAG")
                structured_output = gr.Markdown(label="Structured RAG")
            gr.Markdown("### 引用校验 / 回答自检")
            comparison_checks = gr.Markdown(label="三策略自检摘要")
            gr.Markdown("### 检索到的民法典条文（优先显示 Structured RAG；若无则显示 Basic RAG）")
            evidence_context = gr.Markdown(label="检索到的民法典条文")
            gr.Examples(examples=EXAMPLE_QUESTIONS, inputs=comparison_question)
            comparison_button.click(
                run_strategy_comparison,
                inputs=[comparison_question, comparison_top_k, comparison_retrieval_mode],
                outputs=[prompt_output, basic_output, structured_output, comparison_checks, evidence_context],
            )
    return demo


def main() -> None:
    """根据项目配置启动 Gradio demo。"""
    settings = get_settings()
    demo = build_demo()
    demo.launch(server_name=settings.app.host, server_port=settings.app.port, share=settings.app.share)


if __name__ == "__main__":
    main()
