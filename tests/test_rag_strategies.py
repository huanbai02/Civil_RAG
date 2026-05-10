"""测试 RAG prompt 构建和策略编排行为。"""
from dataclasses import dataclass

from src.rag.prompts import STRUCTURED_REQUIRED_SECTIONS
from src.rag.prompt_builder import build_basic_rag_messages, build_structured_rag_messages
from src.rag.strategies import BasicRAGStrategy, PromptOnlyStrategy, StructuredRAGStrategy
from src.schemas import RetrievedArticle


class FakeLLMClient:
    """用于在不调用 API 的情况下检查策略 prompt 的轻量假 LLM client。"""

    def __init__(self, content="模型回答"):
        self.content = content
        self.last_messages = None

    def chat(self, messages):
        self.last_messages = messages
        return type("LLMResponse", (), {"content": self.content, "latency_ms": 12.0, "model_name": "fake"})()


@dataclass
class FakeRetrieverResult:
    """与 ArticleRetriever.retrieve 输出兼容的返回类型。"""

    retrieved_articles: list[RetrievedArticle]


class FakeRetriever:
    """返回确定性法条证据的假检索器。"""

    def __init__(self, articles):
        self.articles = articles
        self.last_query = None
        self.last_top_k = None

    def retrieve(self, query, top_k):
        self.last_query = query
        self.last_top_k = top_k
        return FakeRetrieverResult(retrieved_articles=self.articles)


def sample_article():
    """构造策略测试使用的代表性检索法条。"""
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
    """Structured RAG prompt 应明确要求四个固定栏目。"""
    messages = build_structured_rag_messages("口头合同有效吗？", [sample_article()])
    combined = "\n".join(message.content for message in messages)

    for section_name in STRUCTURED_REQUIRED_SECTIONS:
        assert section_name in combined
    assert "第四百六十九条" in combined


def test_basic_rag_prompt_includes_retrieved_article_context():
    """Basic RAG prompt 应包含检索到的民法典证据。"""
    messages = build_basic_rag_messages("口头合同有效吗？", [sample_article()])
    combined = "\n".join(message.content for message in messages)

    assert "口头合同有效吗" in combined
    assert "第四百六十九条" in combined
    assert "不得编造" in combined


def test_prompt_only_strategy_does_not_call_retriever():
    """Prompt-only 基线只应调用 LLM client。"""
    llm_client = FakeLLMClient(content="baseline answer")
    strategy = PromptOnlyStrategy(llm_client=llm_client)

    answer = strategy.run("口头合同有效吗？")

    assert answer.strategy == "prompt_only"
    assert answer.retrieved_articles == []
    assert llm_client.last_messages is not None


def test_structured_rag_strategy_uses_retriever_and_returns_articles():
    """Structured RAG 应先检索法条再调用 LLM。"""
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
