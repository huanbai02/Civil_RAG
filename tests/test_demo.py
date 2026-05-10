"""Tests for demo formatting helpers and app construction."""

from app.demo import (
    EXAMPLE_QUESTIONS,
    build_demo,
    format_retrieved_articles_markdown,
    get_comparison_evidence_articles,
)
from src.schemas import RetrievedArticle, StructuredAnswer


def test_format_retrieved_articles_markdown_includes_article_numbers():
    """Demo retrieval display should expose article number and score."""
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
    assert "score=1.0860" in markdown
    assert "口头形式" in markdown


def test_build_demo_returns_gradio_blocks_without_launching_server():
    """App construction should be importable and not launch a server in tests."""
    demo = build_demo()

    assert demo is not None
    assert "口头约定的合同有效吗？" in EXAMPLE_QUESTIONS


def test_get_comparison_evidence_articles_prefers_structured_rag_once():
    """Comparison demo should show one evidence panel instead of duplicate columns."""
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
