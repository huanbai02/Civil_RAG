"""测试民法典法条引用校验的确定性规则。"""

from src.rag.citation_verifier import verify_citations
from src.schemas import RetrievedArticle


def _article(number: str, number_int: int) -> RetrievedArticle:
    """创建引用校验测试使用的最小检索法条。"""
    return RetrievedArticle(
        article_id=f"article_{number_int:04d}",
        article_number=number,
        article_number_int=number_int,
        article_text="测试法条正文",
        score=1.0,
    )


def test_supported_citation_exists_and_comes_from_retrieved_context():
    """回答引用的法条存在且来自当前检索上下文时，应计为 supported。"""
    result = verify_citations(
        "依据第四百六十九条，口头形式也可能有效。",
        retrieved_articles=[_article("第四百六十九条", 469)],
        strategy="structured_rag",
    )

    assert result["cited_articles"] == ["第四百六十九条"]
    assert result["supported_citations"] == ["第四百六十九条"]
    assert result["unsupported_citations"] == []
    assert result["invalid_citations"] == []


def test_existing_citation_not_in_retrieved_context_is_unsupported():
    """存在于民法典但未进入本次检索上下文的引用，应计为 unsupported。"""
    result = verify_citations(
        "依据第五百零九条，当事人应当全面履行义务。",
        retrieved_articles=[_article("第四百六十九条", 469)],
        strategy="structured_rag",
    )

    assert result["supported_citations"] == []
    assert result["unsupported_citations"] == ["第五百零九条"]
    assert result["invalid_citations"] == []


def test_non_existing_citation_is_invalid():
    """民法典中不存在的法条编号应计为 invalid。"""
    result = verify_citations(
        "依据第二千零一条，可以这样处理。",
        retrieved_articles=[_article("第四百六十九条", 469)],
        strategy="structured_rag",
    )

    assert result["invalid_citations"] == ["第二千零一条"]
    assert result["unsupported_citations"] == []
    assert result["supported_citations"] == []


def test_answer_without_citations_returns_empty_lists():
    """回答没有法条编号时，所有引用列表都应为空。"""
    result = verify_citations(
        "需要结合具体事实判断，本回答仅供参考。",
        retrieved_articles=[_article("第四百六十九条", 469)],
        strategy="structured_rag",
    )

    assert result["cited_articles"] == []
    assert result["supported_citations"] == []
    assert result["unsupported_citations"] == []
    assert result["invalid_citations"] == []


def test_duplicate_citations_are_deduplicated_in_first_seen_order():
    """重复出现的同一法条应按首次出现顺序去重。"""
    result = verify_citations(
        "第四百六十九条说明合同形式；第四百六十九条还可继续解释；第五百零九条涉及履行。",
        retrieved_articles=[_article("第四百六十九条", 469), _article("第五百零九条", 509)],
        strategy="structured_rag",
    )

    assert result["cited_articles"] == ["第四百六十九条", "第五百零九条"]
    assert result["supported_citations"] == ["第四百六十九条", "第五百零九条"]


def test_prompt_only_does_not_mark_existing_citations_as_unsupported():
    """Prompt-only 没有检索上下文，不应把存在的法条强行判为 unsupported。"""
    result = verify_citations(
        "依据第四百六十九条，合同可以采用口头形式。",
        retrieved_articles=[],
        strategy="prompt_only",
    )

    assert result["cited_articles"] == ["第四百六十九条"]
    assert result["unsupported_citations"] == []
    assert result["supported_citations"] == []
    assert result["invalid_citations"] == []
