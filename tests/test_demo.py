"""验证 demo 文案、格式化辅助函数和应用构建。"""

from app.demo import (
    EXAMPLE_QUESTIONS,
    STRATEGY_LABELS,
    build_demo,
    format_answer_check_markdown,
    format_latency_summary,
    format_retrieved_articles_markdown,
    get_comparison_evidence_articles,
)
from src.schemas import AnswerCheckResult, CitationVerificationResult, RetrievedArticle, StructuredAnswer


def test_format_retrieved_articles_markdown_includes_article_numbers():
    """检索证据面板应展示法条编号、分数和法条正文。"""
    article = RetrievedArticle(
        article_id="article_0469",
        article_number="第四百六十九条",
        article_number_int=469,
        article_text="当事人订立合同，可以采用书面形式、口头形式或者其他形式。",
        book="第三编 合同",
        chapter="第二章 合同的订立",
        section=None,
        score=1.086,
    )

    markdown = format_retrieved_articles_markdown([article])

    assert "第四百六十九条" in markdown
    assert "相关度分数=1.0860" in markdown
    assert "口头形式" in markdown


def test_format_latency_summary_uses_chinese_labels():
    """状态栏应使用中文标签展示策略、模型和延迟。"""
    answer = StructuredAnswer(
        question="口头约定的合同有效吗？",
        strategy="structured_rag",
        answer_text="回答",
        model_name="demo-model",
        latency_ms=12.3,
        metadata={"retrieval_mode": "hybrid"},
    )

    summary = format_latency_summary(answer)

    assert "策略=structured_rag" in summary
    assert "检索模式=hybrid" in summary
    assert "模型=demo-model" in summary
    assert "延迟=12.30 ms" in summary
    assert "strategy=" not in summary
    assert "latency=" not in summary


def test_format_answer_check_markdown_includes_citation_and_warning_summary():
    """自检展示区域应包含引用统计和 warning 摘要。"""
    answer = StructuredAnswer(
        question="口头约定的合同有效吗？",
        strategy="structured_rag",
        answer_text="回答",
        answer_check=AnswerCheckResult(
            passed=False,
            warnings=["回答引用了存在但未出现在本次检索上下文中的法条：第五百零九条"],
            warning_count=1,
            has_disclaimer=True,
            citation_verification=CitationVerificationResult(
                cited_articles=["第五百零九条"],
                unsupported_citations=["第五百零九条"],
                citation_count=1,
                unsupported_citation_count=1,
            ),
        ),
    )

    markdown = format_answer_check_markdown(answer)

    assert "自检通过" in markdown
    assert "未检索支持 1" in markdown
    assert "第五百零九条" in markdown


def test_build_demo_uses_chinese_tabs_and_labels_without_launching_server():
    """Demo 构建应可导入，且主要页面文案为中文。"""
    demo = build_demo()
    config_text = str(demo.config)

    assert demo is not None
    assert "口头约定的合同有效吗？" in EXAMPLE_QUESTIONS
    assert STRATEGY_LABELS["prompt_only"] == "Prompt-only 基线"
    assert "单策略问答" in config_text
    assert "三策略对比" in config_text
    assert "检索到的民法典条文" in config_text
    assert "检索模式" in config_text
    assert "hybrid" in config_text
    assert "引用校验 / 回答自检" in config_text
    assert "Single Strategy Demo" not in config_text
    assert "Strategy Comparison Demo" not in config_text
    assert "Retrieved Civil Code Articles" not in config_text


def test_get_comparison_evidence_articles_prefers_structured_rag_once():
    """策略对比页只展示一组证据，并优先使用 Structured RAG 的检索结果。"""
    basic_article = RetrievedArticle(
        article_id="article_0135",
        article_number="第一百三十五条",
        article_number_int=135,
        article_text="民事法律行为可以采用书面形式、口头形式或者其他形式。",
        book="第一编 总则",
        chapter="第六章 民事法律行为",
        section="第一节 一般规定",
        score=0.9575,
    )
    structured_article = RetrievedArticle(
        article_id="article_0469",
        article_number="第四百六十九条",
        article_number_int=469,
        article_text="当事人订立合同，可以采用书面形式、口头形式或者其他形式。",
        book="第三编 合同",
        chapter="第二章 合同的订立",
        section=None,
        score=1.0860,
    )
    answers = {
        "basic_rag": StructuredAnswer(
            question="口头约定的合同有效吗？",
            strategy="basic_rag",
            answer_text="",
            retrieved_articles=[basic_article],
        ),
        "structured_rag": StructuredAnswer(
            question="口头约定的合同有效吗？",
            strategy="structured_rag",
            answer_text="",
            retrieved_articles=[structured_article],
        ),
    }

    evidence = get_comparison_evidence_articles(answers)

    assert evidence == [structured_article]
