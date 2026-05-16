"""测试 reranker retrieval-only evaluation 脚本的纯数据处理逻辑。"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from src.retrieval.base import RetrieverResult
from src.schemas import RetrievedArticle


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "08_run_reranker_evaluation.py"
SPEC = importlib.util.spec_from_file_location("reranker_evaluation_script", SCRIPT_PATH)
assert SPEC is not None
assert SPEC.loader is not None
reranker_eval = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = reranker_eval
SPEC.loader.exec_module(reranker_eval)


def _article(number: str, number_int: int, text: str = "测试正文") -> RetrievedArticle:
    """构造 reranker evaluation 测试使用的检索法条。"""
    return RetrievedArticle(
        article_id=f"article_{number_int:04d}",
        article_number=number,
        article_number_int=number_int,
        article_text=text,
        score=1.0,
        metadata={"retrieval_source": "hybrid"},
    )


class FakeRetriever:
    """记录 top_k 并返回固定候选的假检索器。"""

    def __init__(self, articles: list[RetrievedArticle] | None = None, error: Exception | None = None) -> None:
        self.articles = articles or []
        self.error = error
        self.last_top_k: int | None = None

    def retrieve(self, query: str, top_k: int = 10) -> RetrieverResult:
        self.last_top_k = top_k
        if self.error:
            raise self.error
        return RetrieverResult(query=query, top_k=top_k, retrieved_articles=self.articles[:top_k])


class ReverseReranker:
    """反转候选顺序的假 reranker，用于验证 candidate_k 和 top-k 生效。"""

    reranker_type = "reverse"

    def rerank(self, query: str, articles: list[RetrievedArticle]):
        return [
            reranker_eval.RerankedArticle(article=article, rerank_score=float(index), original_rank=index)
            for index, article in enumerate(reversed(articles), start=1)
        ]


def test_reranked_retriever_uses_candidate_k_before_final_top_k():
    """实验检索器应先取 candidate_k 候选，再重排截断到最终 top-k。"""
    articles = [_article("第一条", 1), _article("第二条", 2), _article("第三条", 3)]
    base = FakeRetriever(articles)
    retriever = reranker_eval.RerankedRetriever(
        base_retriever=base,
        reranker=ReverseReranker(),
        run_id="test",
        candidate_k=3,
        reranker_type="reverse",
    )

    result = retriever.retrieve("测试问题", top_k=2)

    assert base.last_top_k == 3
    assert [article.article_number for article in result.retrieved_articles] == ["第三条", "第二条"]
    assert result.retrieved_articles[0].metadata["reranker_type"] == "reverse"


def test_error_rows_do_not_break_reranker_evaluation(tmp_path: Path):
    """单个 reranker 检索器报错应写入 error 行，不应中断整体实验。"""
    questions = [
        {"question_id": "q001", "question": "租赁合同", "scenario": "租赁", "gold_articles": ["第一条"]}
    ]
    retrievers = {"broken": FakeRetriever(error=RuntimeError("reranker 失败"))}

    run_result = reranker_eval.run_reranker_experiment(
        questions=questions,
        retrievers=retrievers,
        configs=[reranker_eval.RerankerExperimentConfig("broken", 20, "lexical", False)],
        output_dir=tmp_path,
        top_k=10,
        eval_path=Path("data/evaluation/eval_questions.json"),
        limit=None,
        cross_encoder_status="未启用。",
    )

    assert run_result.results_path.exists()
    assert run_result.scenario_path.exists()
    assert run_result.report_path.exists()
    assert "reranker 失败" in run_result.raw_metrics_by_question_path.read_text(encoding="utf-8")


def test_reranker_report_contains_required_chinese_sections():
    """reranker Markdown 报告应包含必要中文章节和边界说明。"""
    result_rows = [
        {
            "run_id": "hybrid_baseline",
            "candidate_k": 20,
            "reranker_type": "none",
            "top1_hit_rate": 0.3,
            "recall_at_3": 0.4,
            "recall_at_5": 0.5,
            "recall_at_10": 0.6,
            "mean_mrr": 0.35,
            "mean_gold_coverage_at_5": 0.5,
            "average_retrieval_latency_ms": 10.0,
            "error_count": 0,
        },
        {
            "run_id": "hybrid_candidate20_lexical_rerank",
            "candidate_k": 20,
            "reranker_type": "lexical",
            "top1_hit_rate": 0.4,
            "recall_at_3": 0.45,
            "recall_at_5": 0.55,
            "recall_at_10": 0.6,
            "mean_mrr": 0.4,
            "mean_gold_coverage_at_5": 0.55,
            "average_retrieval_latency_ms": 12.0,
            "error_count": 0,
        },
    ]
    scenario_rows = [
        {
            "run_id": "hybrid_candidate20_lexical_rerank",
            "scenario": "买卖合同",
            "candidate_k": 20,
            "reranker_type": "lexical",
            "evaluated_question_count": 9,
            "recall_at_5": 0.5,
            "recall_at_10": 0.6,
            "mean_mrr": 0.4,
        }
    ]

    report = reranker_eval.build_reranker_report(
        result_rows=result_rows,
        scenario_rows=scenario_rows,
        eval_path=Path("data/evaluation/eval_questions.json"),
        top_k=10,
        limit=None,
        cross_encoder_status="CrossEncoder 未启用。",
    )

    assert "# 轻量 Reranker 可行性实验报告" in report
    assert "## 1. 实验目的" in report
    assert "## 2. 实验边界" in report
    assert "## 5. 买卖合同和租赁场景指标表" in report
    assert "## 7. 是否建议将 reranker 接入主流程" in report
    assert "不调用生成 LLM" in report
    assert "不修改 eval_questions.json" in report
