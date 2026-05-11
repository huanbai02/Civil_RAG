"""Typed data schemas for the civil_code_rag project."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class CivilCodeArticle(BaseModel):
    article_id: str
    law_name: str = "中华人民共和国民法典"
    book: Optional[str] = None
    chapter: Optional[str] = None
    section: Optional[str] = None
    article_number: str
    article_number_int: int
    article_text: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RetrievedArticle(BaseModel):
    article_id: str
    article_number: str
    article_number_int: int
    article_text: str
    book: Optional[str] = None
    chapter: Optional[str] = None
    section: Optional[str] = None
    score: float
    metadata: Dict[str, Any] = Field(default_factory=dict)


class AnswerSection(BaseModel):
    title: str
    content: str


class CitationVerificationResult(BaseModel):
    """回答中民法典法条引用的确定性校验结果。"""

    cited_articles: List[str] = Field(default_factory=list)
    supported_citations: List[str] = Field(default_factory=list)
    unsupported_citations: List[str] = Field(default_factory=list)
    invalid_citations: List[str] = Field(default_factory=list)
    citation_count: int = 0
    supported_citation_count: int = 0
    unsupported_citation_count: int = 0
    invalid_citation_count: int = 0
    prompt_only_mode: bool = False


class AnswerCheckResult(BaseModel):
    """回答格式、安全边界和引用自检结果。"""

    passed: bool
    warnings: List[str] = Field(default_factory=list)
    warning_count: int = 0
    missing_sections: List[str] = Field(default_factory=list)
    has_disclaimer: bool = False
    has_litigation_guarantee: bool = False
    has_formal_legal_opinion: bool = False
    citation_verification: CitationVerificationResult = Field(default_factory=CitationVerificationResult)


class StructuredAnswer(BaseModel):
    question: str
    strategy: str
    answer_text: str
    sections: List[AnswerSection] = Field(default_factory=list)
    retrieved_articles: List[RetrievedArticle] = Field(default_factory=list)
    disclaimer: str = (
        "本回答仅供学习与信息检索参考，不构成正式法律意见，也不能替代律师建议。"
    )
    model_name: Optional[str] = None
    latency_ms: Optional[float] = None
    answer_check: Optional[AnswerCheckResult] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class EvaluationQuestion(BaseModel):
    question_id: str
    question: str
    scenario: str
    gold_articles: List[str] = Field(default_factory=list)
    difficulty: str = "medium"
    expected_behavior: str = ""


class EvaluationResult(BaseModel):
    question_id: str
    strategy: str
    answer: StructuredAnswer
    metrics: Dict[str, Any] = Field(default_factory=dict)
