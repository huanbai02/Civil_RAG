"""三种 RAG 策略的编排层。

本模块把 prompt 构建器、LLM client 和可选的法条检索器连接起来。
本模块不负责 FAISS 向量库细节，也不直接处理 HTTP 请求。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from src.llm.llm_client import LLMClient, LLMMessage
from src.retrieval.retriever import ArticleRetriever
from src.schemas import AnswerCheckResult, RetrievedArticle, StructuredAnswer

from .answer_checker import check_answer
from .prompt_builder import (
    build_basic_rag_messages,
    build_prompt_only_messages,
    build_structured_rag_messages,
)


class ChatClient(Protocol):
    """RAG 策略所需的最小聊天客户端接口。"""

    def chat(self, messages: list[LLMMessage]):
        """发送消息并返回包含内容、延迟和模型名的响应对象。"""


@dataclass
class PromptOnlyStrategy:
    """不检索民法典法条的 Prompt-only 基线策略。"""

    llm_client: ChatClient
    strategy_name: str = "prompt_only"

    def run(self, question: str, top_k: int = 0) -> StructuredAnswer:
        """直接调用 LLM 运行基线策略。

        参数：
            question: 用户问题。
            top_k: Prompt-only 不使用该参数，仅用于保持统一策略接口。

        返回：
            不包含检索法条的结构化回答对象。
        """
        messages = build_prompt_only_messages(question)
        llm_response = self.llm_client.chat(messages)
        return build_answer(question, self.strategy_name, llm_response, [])


@dataclass
class BasicRAGStrategy:
    """先检索法条、再使用自由格式 prompt 回答的 Basic RAG 策略。"""

    llm_client: ChatClient
    retriever: ArticleRetriever
    strategy_name: str = "basic_rag"

    def run(self, question: str, top_k: int = 5) -> StructuredAnswer:
        """检索民法典法条，并使用 Basic RAG prompt 生成回答。"""
        retrieval_result = self.retriever.retrieve(question, top_k=top_k)
        messages = build_basic_rag_messages(question, retrieval_result.retrieved_articles)
        llm_response = self.llm_client.chat(messages)
        return build_answer(question, self.strategy_name, llm_response, retrieval_result.retrieved_articles)


@dataclass
class StructuredRAGStrategy:
    """带固定输出栏目的 Structured RAG 策略。"""

    llm_client: ChatClient
    retriever: ArticleRetriever
    strategy_name: str = "structured_rag"

    def run(self, question: str, top_k: int = 5) -> StructuredAnswer:
        """检索法条，并要求模型生成固定栏目形式的民法典解释。"""
        retrieval_result = self.retriever.retrieve(question, top_k=top_k)
        messages = build_structured_rag_messages(question, retrieval_result.retrieved_articles)
        llm_response = self.llm_client.chat(messages)
        return build_answer(question, self.strategy_name, llm_response, retrieval_result.retrieved_articles)


def build_answer(question: str, strategy_name: str, llm_response, retrieved_articles: list[RetrievedArticle]) -> StructuredAnswer:
    """根据 LLM 响应、检索证据和自检结果构造统一回答 schema。"""
    answer_text = llm_response.content
    check_result = check_answer(answer_text, retrieved_articles, strategy_name)
    return StructuredAnswer(
        question=question,
        strategy=strategy_name,
        answer_text=answer_text,
        retrieved_articles=retrieved_articles,
        model_name=getattr(llm_response, "model_name", None),
        latency_ms=getattr(llm_response, "latency_ms", None),
        answer_check=AnswerCheckResult.model_validate(check_result),
    )


def create_strategy(strategy_name: str, llm_client: ChatClient, retriever: ArticleRetriever | None = None):
    """根据策略名称创建 CLI 和 demo 共用的策略对象。

    参数：
        strategy_name: ``prompt_only``、``basic_rag`` 或 ``structured_rag``。
        llm_client: 共享 LLM client。
        retriever: RAG 策略必须提供的检索器。

    异常：
        ValueError: 策略名称未知，或 RAG 策略缺少检索器。
    """
    if strategy_name == "prompt_only":
        return PromptOnlyStrategy(llm_client=llm_client)
    if retriever is None:
        raise ValueError(f"策略 {strategy_name} 需要提供 retriever。")
    if strategy_name == "basic_rag":
        return BasicRAGStrategy(llm_client=llm_client, retriever=retriever)
    if strategy_name == "structured_rag":
        return StructuredRAGStrategy(llm_client=llm_client, retriever=retriever)
    raise ValueError(f"未知策略：{strategy_name}")
