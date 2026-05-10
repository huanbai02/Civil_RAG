"""RAG strategy orchestration for the three coursework modelling strategies.

This module wires together prompt builders, the LLM client, and optional article
retrieval. It does not own vector-store internals or HTTP request details.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from src.llm.llm_client import LLMClient, LLMMessage
from src.retrieval.retriever import ArticleRetriever
from src.schemas import RetrievedArticle, StructuredAnswer

from .prompt_builder import (
    build_basic_rag_messages,
    build_prompt_only_messages,
    build_structured_rag_messages,
)


class ChatClient(Protocol):
    """Minimal chat-client interface required by strategies."""

    def chat(self, messages: list[LLMMessage]):
        """Send messages and return an object with content/latency/model fields."""


@dataclass
class PromptOnlyStrategy:
    """Prompt-only baseline that does not retrieve Civil Code articles."""

    llm_client: ChatClient
    strategy_name: str = "prompt_only"

    def run(self, question: str, top_k: int = 0) -> StructuredAnswer:
        """Run the baseline strategy directly against the LLM.

        Args:
            question: User question.
            top_k: Ignored for prompt-only, kept for a stable strategy interface.

        Returns:
            A StructuredAnswer with no retrieved articles.
        """
        messages = build_prompt_only_messages(question)
        llm_response = self.llm_client.chat(messages)
        return build_answer(question, self.strategy_name, llm_response, [])


@dataclass
class BasicRAGStrategy:
    """Basic RAG strategy that retrieves articles and uses a free-form prompt."""

    llm_client: ChatClient
    retriever: ArticleRetriever
    strategy_name: str = "basic_rag"

    def run(self, question: str, top_k: int = 5) -> StructuredAnswer:
        """Retrieve Civil Code articles and answer with Basic RAG prompting."""
        retrieval_result = self.retriever.retrieve(question, top_k=top_k)
        messages = build_basic_rag_messages(question, retrieval_result.retrieved_articles)
        llm_response = self.llm_client.chat(messages)
        return build_answer(question, self.strategy_name, llm_response, retrieval_result.retrieved_articles)


@dataclass
class StructuredRAGStrategy:
    """Structured RAG strategy with mandatory output sections."""

    llm_client: ChatClient
    retriever: ArticleRetriever
    strategy_name: str = "structured_rag"

    def run(self, question: str, top_k: int = 5) -> StructuredAnswer:
        """Retrieve articles and request a fixed-section Civil Code explanation."""
        retrieval_result = self.retriever.retrieve(question, top_k=top_k)
        messages = build_structured_rag_messages(question, retrieval_result.retrieved_articles)
        llm_response = self.llm_client.chat(messages)
        return build_answer(question, self.strategy_name, llm_response, retrieval_result.retrieved_articles)


def build_answer(question: str, strategy_name: str, llm_response, retrieved_articles: list[RetrievedArticle]) -> StructuredAnswer:
    """Create the shared answer schema from an LLM response and retrieval evidence."""
    return StructuredAnswer(
        question=question,
        strategy=strategy_name,
        answer_text=llm_response.content,
        retrieved_articles=retrieved_articles,
        model_name=getattr(llm_response, "model_name", None),
        latency_ms=getattr(llm_response, "latency_ms", None),
    )


def create_strategy(strategy_name: str, llm_client: ChatClient, retriever: ArticleRetriever | None = None):
    """Factory for strategy names used by CLI and later demo code.

    Args:
        strategy_name: One of ``prompt_only``, ``basic_rag``, or ``structured_rag``.
        llm_client: Shared LLM client.
        retriever: Required for RAG strategies.

    Raises:
        ValueError: If strategy name is unknown or retriever is missing for RAG.
    """
    if strategy_name == "prompt_only":
        return PromptOnlyStrategy(llm_client=llm_client)
    if retriever is None:
        raise ValueError(f"Strategy {strategy_name} requires a retriever.")
    if strategy_name == "basic_rag":
        return BasicRAGStrategy(llm_client=llm_client, retriever=retriever)
    if strategy_name == "structured_rag":
        return StructuredRAGStrategy(llm_client=llm_client, retriever=retriever)
    raise ValueError(f"Unknown strategy: {strategy_name}")
