"""Prompt builders for prompt-only, Basic RAG, and Structured RAG.

This module formats user questions and retrieved article evidence into typed LLM
messages. It does not call the model or perform retrieval.
"""
from __future__ import annotations

from typing import Sequence

from src.llm.llm_client import LLMMessage
from src.schemas import RetrievedArticle

from .prompts import BASIC_RAG_INSTRUCTION, STRUCTURED_RAG_INSTRUCTION, SYSTEM_BOUNDARY_PROMPT


def format_retrieved_articles(articles: Sequence[RetrievedArticle], max_article_chars: int = 1200) -> str:
    """Format retrieved article evidence for inclusion in a prompt.

    Args:
        articles: Ranked retrieved article records.
        max_article_chars: Per-article truncation limit to keep prompts bounded.

    Returns:
        A readable context block preserving article number, hierarchy, and text.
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
    """Build messages for the prompt-only baseline without retrieval context."""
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
    """Build messages for Basic RAG with retrieved article context."""
    context = format_retrieved_articles(articles)
    return [
        LLMMessage(role="system", content=SYSTEM_BOUNDARY_PROMPT),
        LLMMessage(
            role="user",
            content=f"{BASIC_RAG_INSTRUCTION}\n\n检索到的民法典条文：\n{context}\n\n用户问题：{question}",
        ),
    ]


def build_structured_rag_messages(question: str, articles: Sequence[RetrievedArticle]) -> list[LLMMessage]:
    """Build messages for Structured RAG with fixed output sections."""
    context = format_retrieved_articles(articles)
    return [
        LLMMessage(role="system", content=SYSTEM_BOUNDARY_PROMPT),
        LLMMessage(
            role="user",
            content=f"{STRUCTURED_RAG_INSTRUCTION}\n\n检索到的民法典条文：\n{context}\n\n用户问题：{question}",
        ),
    ]
