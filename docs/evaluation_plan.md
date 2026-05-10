# Evaluation plan for civil_code_rag

## 1. Goal

Evaluate whether retrieval and structured prompting improve answer grounding, citation behavior, output format, and safety boundaries for everyday Civil Code questions.

## 2. Strategies

The evaluation compares:
- Prompt-only Baseline
- Basic RAG
- Structured RAG

## 3. Evaluation set

Current development file:
- `data/evaluation/eval_questions_sample.json`

Each question contains:
- question_id
- question
- scenario
- gold_articles
- difficulty
- expected_behavior

The current sample set contains 10 questions. It is sufficient for pipeline validation, but the report-stage set should be expanded toward 80–120 questions if time allows.

## 4. Scenario coverage

Current sample categories include:
- contract
- lease / sale
- inheritance
- tort liability
- personality rights
- property rights
- out-of-scope / refusal

Recommended additions:
- more marriage and family questions;
- more multi-article questions;
- more high-risk questions requiring boundary explanations.

## 5. Metrics

Implemented in `src/evaluation/metrics.py`:

- Top-1 Article Hit Rate
- Top-3 Article Recall
- Top-5 Article Recall
- Cited Article Accuracy
- Hallucinated Article Rate
- Format Completeness
- Disclaimer Inclusion Rate
- Average Latency

## 6. Metric definitions

Citation grounding is measured relative to retrieved context. A cited article is counted as hallucinated when the generated answer cites an article that was not included in retrieved articles for that answer.

Format completeness is the fraction of required Structured RAG sections present in the generated answer.

Disclaimer inclusion checks for common disclaimer phrases such as “不构成正式法律意见”.

## 7. Running evaluation

Small single-strategy development run:

```bash
python scripts/04_run_evaluation.py --limit 1 --strategies structured_rag --top-k 3
```

Default development run:

```bash
python scripts/04_run_evaluation.py
```

## 8. Outputs

- `outputs/evaluation_results/predictions.json`
- `outputs/evaluation_results/metrics_by_question.csv`
- `outputs/evaluation_results/metrics_by_strategy.csv`

## 9. Qualitative cases

Qualitative case export helper:
- `src/evaluation/qualitative_export.py`

Recommended case types for the report:
- RAG success case
- Prompt-only failure case
- Basic RAG retrieved correctly but explained weakly
- Structured RAG complete answer
- Retrieval failure
- Multi-article question
- Out-of-scope question
- High-risk legal question

## 10. Risks

- The sample set is small and not final.
- Metrics are engineering metrics and should be explained clearly in the report.
- Real model calls may fail due to network or endpoint availability; the runner records per-question errors instead of stopping the full batch.
