"""Tests for RAG prompt building and strategy orchestration."""
from dataclasses import dataclass

from src.rag.prompts import STRUCTURED_REQUIRED_SECTIONS
from src.rag.prompt_builder import build_basic_rag_messages, build_structured_rag_messages
from src.rag.strategies import BasicRAGStrategy, PromptOnlyStrategy, StructuredRAGStrategy
from src.schemas import RetrievedArticle


class FakeLLMClient:
    """Small fake LLM client used to inspect strategy prompts without API calls."""

    def __init__(self, content="模型回答"):
        self.content = content
        self.last_messages = None

    def chat(self, messages):
        self.last_messages = messages
        return type("LLMResponse", (), {"content": self.content, "latency_ms": 12.0, "model_name": "fake"})()


@dataclass
class FakeRetrieverResult:
    """Return type compatible with ArticleRetriever.retrieve output."""

    retrieved_articles: list[RetrievedArticle]


class FakeRetriever:
    """Retriever fake returning deterministic article evidence."""

    def __init__(self, articles):
        self.articles = articles
        self.last_query = None
        self.last_top_k = None

    def retrieve(self, query, top_k):
        self.last_query = query
        self.last_top_k = top_k
        return FakeRetrieverResult(retrieved_articles=self.articles)


def sample_article():
    """Build a representative retrieved Civil Code article for strategy tests."""
    return RetrievedArticle(
        article_id="article_0469",
        article_number="第四百六十九条",
        article_number_int=469,
        article_text="当事人订立合同，可以采用书面形式、口头形式或者其他形式。",
        book="第三编 合同",
        chapter="第二章 合同的订立",
        section=None,
        score=1.0,
    )


def test_structured_prompt_requires_all_four_sections():
    """Structured RAG prompt should explicitly require the four fixed sections."""
    messages = build_structured_rag_messages("口头合同有效吗？", [sample_article()])
    combined = "\n".join(message.content for message in messages)

    for section_name in STRUCTURED_REQUIRED_SECTIONS:
        assert section_name in combined
    assert "第四百六十九条" in combined


def test_basic_rag_prompt_includes_retrieved_article_context():
    """Basic RAG prompt should include retrieved Civil Code evidence."""
    messages = build_basic_rag_messages("口头合同有效吗？", [sample_article()])
    combined = "\n".join(message.content for message in messages)

    assert "口头合同有效吗" in combined
    assert "第四百六十九条" in combined
    assert "不得编造" in combined


def test_prompt_only_strategy_does_not_call_retriever():
    """Prompt-only baseline should call only the LLM client."""
    llm_client = FakeLLMClient(content="baseline answer")
    strategy = PromptOnlyStrategy(llm_client=llm_client)

    answer = strategy.run("口头合同有效吗？")

    assert answer.strategy == "prompt_only"
    assert answer.retrieved_articles == []
    assert llm_client.last_messages is not None


def test_structured_rag_strategy_uses_retriever_and_returns_articles():
    """Structured RAG should retrieve articles before calling the LLM."""
    article = sample_article()
    retriever = FakeRetriever([article])
    llm_client = FakeLLMClient(content="【相关民法典条文】第四百六十九条\n【通俗解释】可以。\n【适用边界】需看具体约定。\n【免责声明】仅供参考。")
    strategy = StructuredRAGStrategy(llm_client=llm_client, retriever=retriever)

    answer = strategy.run("口头合同有效吗？", top_k=3)

    assert retriever.last_query == "口头合同有效吗？"
    assert retriever.last_top_k == 3
    assert answer.strategy == "structured_rag"
    assert answer.retrieved_articles == [article]
    assert "【免责声明】" in answer.answer_text
