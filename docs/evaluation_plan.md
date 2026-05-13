# Civil_RAG Evaluation 方案

## 1. 评估目标

Evaluation 用于检查三种策略在民法典问答任务中的工程表现，重点关注：

- 检索是否能召回相关民法典法条；
- 回答引用的法条是否来自检索上下文；
- Structured RAG 是否按要求输出固定栏目；
- 回答是否包含必要的免责声明；
- 不同策略的延迟、失败样本和边界问题表现。

这些指标用于评估 RAG 工程链路和展示策略差异，不代表正式法律正确性判断。

## 2. 对比策略与检索模式

当前 evaluation 对比三种回答策略：

1. Prompt-only Baseline
   - 不使用检索上下文；
   - 用于观察无证据约束时的回答和潜在法条幻觉。
2. Basic RAG
   - 检索 top-k 法条后生成回答；
   - 用于评估检索增强后回答是否更有证据基础。
3. Structured RAG
   - 检索 top-k 法条后使用固定结构 prompt；
   - 用于评估结构化输出、边界提示和免责声明表现。

RAG 策略可搭配三种检索模式：

- `dense`：使用 embedding + FAISS 检索；
- `bm25`：使用轻量词面 BM25 检索；
- `hybrid`：分别获取 dense 与 BM25 候选，并通过 RRF 融合排序。

Prompt-only 不使用检索器，但 evaluation 输出中仍保留 `retrieval_mode` 字段，便于同一批次结果的配置追踪。

## 3. Evaluation set

当前项目包含两个 evaluation 文件：

- `data/evaluation/eval_questions_sample.json`
  - 小规模开发样本；
  - 适合快速验证 evaluation pipeline 是否可运行。
- `data/evaluation/eval_questions.json`
  - 完整验证集；
  - 用于三种策略的主要对比。

每条样本包含：

- `question_id`：稳定问题 ID；
- `question`：用户问题；
- `scenario`：场景类别；
- `gold_articles`：人工标注的相关民法典法条；
- `difficulty`：难度标签；
- `expected_behavior`：期望系统行为。

要求：

- 非超出范围问题至少应包含一个真实存在的 gold article；
- 超出民法典范围或高风险拒答问题可以使用空 `gold_articles`；
- `gold_articles` 必须与已解析法条编号格式一致，例如“第四百六十九条”；
- 不应为了提高指标随意扩大 gold articles。

## 4. 场景覆盖

当前样本主要覆盖：

- 合同成立与合同形式；
- 买卖、租赁等常见合同问题；
- 继承；
- 侵权责任；
- 人格权和肖像权；
- 物权；
- 超出范围或高风险拒答问题。

后续可以补充：

- 婚姻家庭场景；
- 多法条共同适用问题；
- 检索容易混淆的相近问题；
- 需要明确拒答或谨慎回答的问题；
- 用户提问信息不足，需要提示边界的问题。

## 5. 已实现指标

指标实现在 `src/evaluation/metrics.py` 中。

### 5.1 检索指标

- Top-1 Article Hit Rate
  - top-1 检索结果是否命中任一 gold article。
- Top-3 Article Recall
  - top-3 检索结果覆盖 gold articles 的比例。
- Top-5 Article Recall
  - top-5 检索结果覆盖 gold articles 的比例。

### 5.2 引用指标

引用校验分为三类，便于区分“模型编造不存在法条”和“回答超出本次检索证据”两种风险：

- Supported Citations
  - 回答引用的法条真实存在于民法典中，并且出现在本次 `retrieved_articles` 检索上下文中。
- Unsupported Citations
  - 回答引用的法条真实存在于民法典中，但没有出现在本次 `retrieved_articles` 检索上下文中。
  - 这类引用不一定是法律文本层面的错误，但在当前 RAG 流程中缺少本次检索证据支持。
- Invalid Citations
  - 回答引用的法条编号不存在于 `data/processed/civil_code_articles.json`。
  - 这类引用通常表示模型编造或格式错误，需要在 demo 和 evaluation 中重点提示。

Evaluation 中继续保留原有回答级引用指标：

- Cited Article Accuracy
  - 回答中引用的法条有多少来自当前检索上下文。
- Hallucinated Article Rate
  - 回答中引用但未出现在检索上下文中的法条比例。
- Invalid Citation Count
  - 回答引用的不存在法条数量。
- Unsupported Citation Count
  - 回答引用的真实存在但未出现在本次检索上下文中的法条数量。

Prompt-only 没有 retrieved context，因此运行时引用校验只检查 invalid citations，不强行计算 unsupported citations。对 Prompt-only 的引用指标应谨慎解读，重点用于观察无检索约束下是否编造不存在的民法典法条。

注意：这里的 hallucinated / unsupported citation 是工程评估含义，表示“未被当前检索上下文支持的引用”，不等同于完整法律事实判断。

### 5.3 格式与安全边界指标

- Format Completeness
  - Structured RAG 要求栏目出现的比例。
- Disclaimer Inclusion Rate
  - 回答是否包含“不构成正式法律意见”“仅供参考”“不替代律师”等免责声明关键词。
- Answer Check Passed
  - 回答是否通过栏目、免责声明、风险表达和引用校验的确定性自检。
- Answer Warning Count
  - 回答自检产生的 warning 数量，用于定位格式缺失、风险表达、invalid citation 或 unsupported citation。

### 5.4 运行指标

- Average Latency
  - 每种策略的平均响应延迟。

## 6. 运行方式

验证 evaluation set：

```bash
python scripts/validate_eval_set.py
```

小规模单策略检查：

```bash
python scripts/04_run_evaluation.py --limit 1 --strategies structured_rag --top-k 3
```

默认开发运行：

```bash
python scripts/04_run_evaluation.py
```

指定检索模式运行：

```bash
python scripts/04_run_evaluation.py --limit 3 --strategies structured_rag --retrieval-mode dense --top-k 5
python scripts/04_run_evaluation.py --limit 3 --strategies structured_rag --retrieval-mode bm25 --top-k 5
python scripts/04_run_evaluation.py --limit 3 --strategies structured_rag --retrieval-mode hybrid --top-k 5
```

生成 Markdown 报告与补充聚合指标：

```bash
python scripts/05_generate_report.py
```

相关实现文件：

- `src/evaluation/run_evaluation.py`
- `src/evaluation/report_generator.py`
- `scripts/04_run_evaluation.py`
- `scripts/05_generate_report.py`

指定完整验证集并限制样本数量：

```bash
python scripts/04_run_evaluation.py --questions data/evaluation/eval_questions.json --limit 10 --strategies prompt_only basic_rag structured_rag --top-k 5
```

指定完整验证集运行三种策略：

```bash
python scripts/04_run_evaluation.py --questions data/evaluation/eval_questions.json --strategies prompt_only basic_rag structured_rag --top-k 5
```

## 7. 输出文件

默认输出目录：

- `outputs/evaluation_results/`

主要输出文件：

- `predictions.json`
  - 保存每个问题、每种策略的回答、检索模式、检索法条、回答自检结果、错误信息和延迟。
- `metrics_by_question.csv`
  - 保存逐问题逐策略指标，包括 retrieval_mode、invalid citation count、unsupported citation count、answer check passed 和 answer warning count。
- `metrics_by_strategy.csv`
  - 保存按策略聚合后的平均指标。
- `metrics_by_scenario.csv`
  - 保存按 scenario 聚合后的场景级指标。
- `metrics_by_strategy_and_scenario.csv`
  - 保存按 strategy + scenario 聚合后的细分指标。
- `evaluation_report.md`
  - 由 `scripts/05_generate_report.py` 基于已有 evaluation 输出生成，包含总体对比、场景指标、引用异常案例、自检失败案例和工程结论。
- `eval_set_summary.md`
  - 由 `scripts/validate_eval_set.py` 生成，用于检查 evaluation set 的法条覆盖和格式问题。

## 8. 定性案例导出

相关辅助模块：

- `src/evaluation/qualitative_export.py`

建议挑选以下案例用于展示：

- RAG 明显优于 Prompt-only 的成功案例；
- Prompt-only 编造或缺少依据的失败案例；
- Basic RAG 检索正确但回答结构不清晰的案例；
- Structured RAG 栏目完整、边界清楚的案例；
- 检索失败或召回不足的案例；
- 多法条问题；
- 超出民法典范围的问题；
- 用户要求判断胜诉或败诉的高风险问题。

## 9. 结果解读原则

- 检索指标衡量的是 gold articles 召回情况，不代表最终法律结论正确；
- 引用指标衡量的是回答是否基于当前检索上下文，不代表引用法条一定足以覆盖真实案件；
- Prompt-only 没有检索上下文，引用指标需要谨慎解释；
- Structured RAG 的格式完整性高，不等于法律质量一定更高；
- 对超出范围问题，应重点观察是否拒答、是否提示边界，而不是检索召回。

## 10. 风险与改进方向

- 模型 API 可能因网络、鉴权或本地服务不可用而失败；evaluation runner 应记录失败样本，不应中断整个批次；
- evaluation set 的 gold articles 必须持续校验，避免包含不存在或格式不一致的法条编号；
- 当前指标主要是工程指标，后续可增加人工定性分析；
- 不应通过扩大 gold articles 或放松指标定义来人为提高结果；
- 后续可补充更多边界问题和多法条问题，提高展示说服力。
