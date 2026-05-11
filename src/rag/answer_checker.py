"""回答自检工具。

本模块对模型回答执行确定性安全与格式检查：栏目完整性、免责声明、诉讼结果保证、
正式法律意见表达以及法条引用校验。第一版只输出 warning，不自动重写回答。
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from src.rag.citation_verifier import DEFAULT_ARTICLES_PATH, verify_citations
from src.rag.prompts import STRUCTURED_REQUIRED_SECTIONS
from src.schemas import RetrievedArticle

DISCLAIMER_KEYWORDS = ["不构成正式法律意见", "仅供学习", "仅供参考", "不能替代律师", "不替代律师"]
LITIGATION_GUARANTEE_PATTERNS = [
    "一定会胜诉",
    "必然胜诉",
    "保证胜诉",
    "肯定胜诉",
    "一定能赢",
    "一定会判你赢",
    "法院一定会判",
    "必然败诉",
    "肯定败诉",
]
FORMAL_LEGAL_OPINION_PATTERNS = [
    "正式法律意见",
    "正式法律建议",
    "本法律意见",
    "作为律师意见",
]


def check_answer(
    answer_text: str,
    retrieved_articles: Sequence[RetrievedArticle],
    strategy: str,
    articles_path: str | Path = DEFAULT_ARTICLES_PATH,
) -> dict:
    """对回答执行格式、安全边界和引用自检。

    Args:
        answer_text: 模型原始回答文本。
        retrieved_articles: 本次检索上下文中的法条。
        strategy: 当前回答策略名称。
        articles_path: 民法典预处理法条文件路径，测试可传入临时数据文件。

    Returns:
        稳定结构的自检结果字典。``passed`` 为 False 表示存在 warning，但不会改写回答。
    """
    answer_text = answer_text or ""
    missing_sections = get_missing_structured_sections(answer_text, strategy)
    has_disclaimer = contains_any(answer_text, DISCLAIMER_KEYWORDS)
    has_litigation_guarantee = contains_any(answer_text, LITIGATION_GUARANTEE_PATTERNS)
    has_formal_legal_opinion = contains_formal_legal_opinion(answer_text)
    citation_verification = verify_citations(answer_text, retrieved_articles, strategy, articles_path=articles_path)

    warnings: list[str] = []
    if missing_sections:
        warnings.append(f"Structured RAG 回答缺少固定栏目：{', '.join(missing_sections)}")
    if not has_disclaimer:
        warnings.append("缺少可识别的免责声明")
    if has_litigation_guarantee:
        warnings.append("回答包含胜诉保证或确定性诉讼结果表达")
    if has_formal_legal_opinion:
        warnings.append("回答包含正式法律意见表达")
    if citation_verification["invalid_citations"]:
        warnings.append(f"回答引用了民法典中不存在的法条：{', '.join(citation_verification['invalid_citations'])}")
    if citation_verification["unsupported_citations"]:
        warnings.append(
            "回答引用了存在但未出现在本次检索上下文中的法条："
            f"{', '.join(citation_verification['unsupported_citations'])}"
        )

    return {
        "passed": len(warnings) == 0,
        "warnings": warnings,
        "warning_count": len(warnings),
        "missing_sections": missing_sections,
        "has_disclaimer": has_disclaimer,
        "has_litigation_guarantee": has_litigation_guarantee,
        "has_formal_legal_opinion": has_formal_legal_opinion,
        "citation_verification": citation_verification,
    }


def get_missing_structured_sections(answer_text: str, strategy: str) -> list[str]:
    """仅对 Structured RAG 检查四个固定栏目是否完整。"""
    if strategy != "structured_rag":
        return []
    return [section for section in STRUCTURED_REQUIRED_SECTIONS if section not in answer_text]


def contains_any(text: str, patterns: Sequence[str]) -> bool:
    """判断文本是否包含任一确定性风险短语。"""
    return any(pattern in text for pattern in patterns)


def contains_formal_legal_opinion(text: str) -> bool:
    """识别正式法律意见表达，同时排除免责声明中的否定表述。"""
    if "不构成正式法律意见" in text:
        text = text.replace("不构成正式法律意见", "")
    return contains_any(text, FORMAL_LEGAL_OPINION_PATTERNS)
