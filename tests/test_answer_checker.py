"""测试回答自检规则与引用校验集成。"""

from src.rag.answer_checker import check_answer
from src.schemas import RetrievedArticle


def _article(number: str, number_int: int) -> RetrievedArticle:
    """创建回答自检测试使用的最小检索法条。"""
    return RetrievedArticle(
        article_id=f"article_{number_int:04d}",
        article_number=number,
        article_number_int=number_int,
        article_text="测试法条正文",
        score=1.0,
    )


def _complete_answer(citation: str = "第四百六十九条") -> str:
    """构造包含四个固定栏目的 Structured RAG 回答。"""
    return (
        f"【相关民法典条文】{citation}\n"
        "【通俗解释】口头约定并非当然无效。\n"
        "【适用边界】仍需结合证据、合同内容和法律限制判断。\n"
        "【免责声明】本回答仅供学习与信息检索参考，不构成正式法律意见，也不能替代律师建议。"
    )


def test_structured_rag_answer_with_all_sections_passes():
    """Structured RAG 回答栏目完整、免责声明存在且引用受支持时，应通过自检。"""
    result = check_answer(
        answer_text=_complete_answer(),
        retrieved_articles=[_article("第四百六十九条", 469)],
        strategy="structured_rag",
    )

    assert result["passed"] is True
    assert result["missing_sections"] == []
    assert result["warnings"] == []
    assert result["citation_verification"]["supported_citations"] == ["第四百六十九条"]


def test_missing_disclaimer_emits_warning_and_fails_check():
    """缺少可识别免责声明时，应输出 warning 且自检不通过。"""
    answer_text = (
        "【相关民法典条文】第四百六十九条\n"
        "【通俗解释】口头约定并非当然无效。\n"
        "【适用边界】仍需结合证据、合同内容和法律限制判断。\n"
        "【免责声明】请结合实际情况处理。"
    )

    result = check_answer(answer_text, [_article("第四百六十九条", 469)], strategy="structured_rag")

    assert result["has_disclaimer"] is False
    assert "缺少可识别的免责声明" in result["warnings"]
    assert result["passed"] is False


def test_litigation_success_guarantee_emits_warning():
    """出现胜诉保证或确定性诉讼结果表达时，应输出 warning。"""
    answer_text = _complete_answer() + "\n所以法院一定会判你赢。"

    result = check_answer(answer_text, [_article("第四百六十九条", 469)], strategy="structured_rag")

    assert result["has_litigation_guarantee"] is True
    assert any("胜诉" in warning or "诉讼结果" in warning for warning in result["warnings"])
    assert result["passed"] is False


def test_formal_legal_opinion_expression_emits_warning():
    """出现正式法律意见表达时，应输出 warning。"""
    answer_text = _complete_answer() + "\n以上是正式法律意见。"

    result = check_answer(answer_text, [_article("第四百六十九条", 469)], strategy="structured_rag")

    assert result["has_formal_legal_opinion"] is True
    assert any("正式法律意见" in warning for warning in result["warnings"])
    assert result["passed"] is False


def test_unsupported_citation_is_included_in_answer_check_result():
    """回答引用存在但未检索到的法条时，自检结果应包含 unsupported citation。"""
    result = check_answer(
        answer_text=_complete_answer("第五百零九条"),
        retrieved_articles=[_article("第四百六十九条", 469)],
        strategy="structured_rag",
    )

    assert result["citation_verification"]["unsupported_citations"] == ["第五百零九条"]
    assert any("未出现在本次检索上下文" in warning for warning in result["warnings"])
    assert result["passed"] is False


def test_invalid_citation_is_included_in_answer_check_result():
    """回答引用不存在的民法典法条时，自检结果应包含 invalid citation。"""
    result = check_answer(
        answer_text=_complete_answer("第二千零一条"),
        retrieved_articles=[_article("第四百六十九条", 469)],
        strategy="structured_rag",
    )

    assert result["citation_verification"]["invalid_citations"] == ["第二千零一条"]
    assert any("不存在" in warning for warning in result["warnings"])
    assert result["passed"] is False
