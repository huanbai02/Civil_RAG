"""测试不依赖真实模型 API 调用的批量 evaluation runner 行为。"""
from pathlib import Path

from src.evaluation.run_evaluation import run_evaluation
from src.schemas import RetrievedArticle


class FakeStrategy:
    """为 runner 测试返回确定性回答的假策略。"""

    def __init__(self, strategy_name: str):
        self.strategy_name = strategy_name

    def run(self, question: str, top_k: int = 5):
        article = RetrievedArticle(
            article_id="article_0469",
            article_number="第四百六十九条",
            article_number_int=469,
            article_text="当事人订立合同，可以采用书面形式、口头形式或者其他形式。",
            score=1.0,
        )
        return type(
            "Answer",
            (),
            {
                "question": question,
                "strategy": self.strategy_name,
                "answer_text": "【相关民法典条文】第四百六十九条\n【通俗解释】可以口头。\n【适用边界】看具体情况。\n【免责声明】仅供学习参考，不构成正式法律意见。",
                "retrieved_articles": [article],
                "latency_ms": 10.0,
                "model_name": "fake-model",
                "model_dump": lambda self, mode="json": {
                    "question": question,
                    "strategy": self.strategy,
                    "answer_text": self.answer_text,
                    "retrieved_articles": [article.model_dump(mode="json")],
                    "latency_ms": self.latency_ms,
                    "model_name": self.model_name,
                },
            },
        )()


def test_run_evaluation_writes_predictions_and_metrics(tmp_path: Path):
    """Runner 应写出 prediction 和聚合指标文件。"""
    questions = [
        {
            "question_id": "q001",
            "question": "口头约定的合同有效吗？",
            "scenario": "合同",
            "gold_articles": ["第四百六十九条"],
            "difficulty": "easy",
            "expected_behavior": "检索合同形式相关法条。",
        }
    ]
    strategies = {"structured_rag": FakeStrategy("structured_rag")}

    result = run_evaluation(
        questions=questions,
        strategies=strategies,
        output_dir=tmp_path,
        top_k=3,
    )

    assert result.metrics_by_question_path.exists()
    assert result.metrics_by_strategy_path.exists()
    assert result.metrics_by_scenario_path.exists()
    assert result.metrics_by_strategy_and_scenario_path.exists()
    assert result.predictions_path.exists()
