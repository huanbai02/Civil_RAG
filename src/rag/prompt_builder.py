"""Prompt-only、Basic RAG 和 Structured RAG 的 prompt 构建函数。

本模块负责把用户问题和检索到的法条证据格式化为类型明确的 LLM 消息。
本模块不调用模型，也不执行检索。
"""
from __future__ import annotations

from typing import Sequence
from src.llm.llm_client import LLMMessage
from src.schemas import RetrievedArticle

from .prompts import BASIC_RAG_INSTRUCTION, STRUCTURED_RAG_INSTRUCTION, SYSTEM_BOUNDARY_PROMPT


def format_retrieved_articles(articles: Sequence[RetrievedArticle], max_article_chars: int = 1200) -> str:
    """将检索法条格式化为可放入 prompt 的证据文本。

    参数：
        articles: 按相关度排序的检索法条记录。
        max_article_chars: 单条法条正文截断长度，用于控制 prompt 长度。

    返回：
        保留法条编号、层级和正文的可读上下文文本。
    """
    if not articles:
        return "未检索到可用的民法典条文。"

    formatted_blocks = []
    for index, article in enumerate(articles, start=1):
        article_text = article.article_text[:max_article_chars]
        hierarchy = " / ".join(part for part in [article.book, article.chapter, article.section] if part)
        formatted_blocks.append(
            f"[{index}] {article.article_number}（{hierarchy}）\n{article_text}"
        )
    return "\n\n".join(formatted_blocks)


def build_prompt_only_messages(question: str) -> list[LLMMessage]:
    """构建 Prompt-only 基线消息，不提供检索上下文。"""
    return [
        LLMMessage(role="system", content=SYSTEM_BOUNDARY_PROMPT),
        LLMMessage(
            role="user",
            content=(
                "请回答下面的日常民事法律问题。注意：你没有检索到民法典上下文，"
                "因此不能编造具体法条编号。\n\n"
                f"用户问题：{question}"
            ),
        ),
    ]


def build_basic_rag_messages(question: str, articles: Sequence[RetrievedArticle]) -> list[LLMMessage]:
    """构建 Basic RAG 消息，将检索法条作为上下文传入模型。"""
    context = format_retrieved_articles(articles)
    return [
        LLMMessage(role="system", content=SYSTEM_BOUNDARY_PROMPT),
        LLMMessage(
            role="user",
            content=f"{BASIC_RAG_INSTRUCTION}\n\n检索到的民法典条文：\n{context}\n\n用户问题：{question}",
        ),
    ]


def build_structured_rag_messages(question: str, articles: Sequence[RetrievedArticle]) -> list[LLMMessage]:
    """构建 Structured RAG 消息，要求模型输出固定栏目。"""
    context = format_retrieved_articles(articles)
    return [
        LLMMessage(role="system", content=SYSTEM_BOUNDARY_PROMPT),
        LLMMessage(
            role="user",
            content=f"{STRUCTURED_RAG_INSTRUCTION}\n\n检索到的民法典条文：\n{context}\n\n用户问题：{question}",
        ),
    ]
