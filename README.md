# Civil_RAG

基于《中华人民共和国民法典》的日常民事法律条文检索与解释系统。

本项目是一个面向中文法律文本的轻量 RAG 工程实践：系统先从民法典法条级知识库中检索相关条文，再调用可配置的生成模型输出结构化、非权威性的通俗解释。项目重点展示数据预处理、Embedding + FAISS 检索、Prompt-only / Basic RAG / Structured RAG 策略对比、evaluation pipeline 与 Gradio demo 的完整工程链路。

本系统只检索和解释民法典条文，不提供正式法律意见，不判断案件胜诉或败诉，也不替代律师。

## 1. 项目亮点

- 法条级知识库：将《中华人民共和国民法典》解析为稳定的 article-level 记录，保留编、章、节、条号和正文。
- 轻量检索架构：使用 SentenceTransformer 生成 embedding，并通过 FAISS 构建本地向量索引；同时支持 BM25 词面检索和 dense + BM25 hybrid 融合检索，便于对比不同召回方式。
- 三种策略对比：支持 Prompt-only、Basic RAG、Structured RAG，便于观察检索增强和结构化 prompt 对回答质量的影响。
- 结构化输出：Structured RAG 固定输出“相关民法典条文、通俗解释、适用边界、免责声明”。
- 可复现评估：提供 evaluation set、批量运行脚本、场景级聚合指标和中文 Markdown 报告生成。
- 运行时可信度检查：生成后执行引用校验和回答自检，区分不存在法条、未由本次检索支持的引用和受支持引用。
- 可展示 demo：提供 Gradio 页面，支持单策略问答和多策略并排对比。
- 清晰边界控制：明确限制系统范围，避免泛法律咨询、编造法条或给出确定性法律结论。

## 2. 系统功能

系统支持：

1. 加载和解析民法典 DOCX 原始文件；
2. 构建法条级 JSON / CSV 数据集；
3. 构建 FAISS 向量库；
4. 根据用户问题检索 top-k 相关法条，检索模式支持 dense、BM25 和 hybrid；
5. 使用可配置 LLM client 生成回答；
6. 运行三种策略：
   - Prompt-only Baseline；
   - Basic RAG；
   - Structured RAG；
7. 批量 evaluation 并输出结果文件；
8. 对生成回答执行引用校验和回答自检；
9. 启动 Gradio demo 展示检索证据、策略差异和自检结果。

系统不做：

- 不提供正式法律咨询；
- 不判断案件胜诉或败诉；
- 不生成起诉状、律师函等正式法律文书；
- 不主动索取身份证号、真实住址、案号等敏感信息；
- 不处理刑事、行政、劳动仲裁等超出民法典范围的问题；
- 不编造不存在的民法典条文或法条编号；
- 不训练大模型，也不实现 LoRA 微调。

## 3. 技术栈

- Python 3.11
- Pydantic：核心数据结构与配置校验
- PyYAML / python-dotenv：配置文件与本地环境变量
- python-docx：解析民法典 DOCX
- SentenceTransformers：中文 embedding 模型
- FAISS：本地向量检索
- Requests：调用 OpenAI-compatible 或其他 HTTP LLM API
- Pandas / CSV / JSON：评估结果与中间数据输出
- Gradio：本地交互式 demo
- Pytest：单元测试与回归检查

## 4. 系统架构

```text
民法典 DOCX 原文
    ↓
法条解析与标准化
    ↓
data/processed/civil_code_articles.json
    ↓
Embedding 模型向量化
    ↓
FAISS 法条级向量库
    ↓
用户问题检索 top-k 法条
    ↓
Prompt-only / Basic RAG / Structured RAG 策略
    ↓
LLM client 生成回答
    ↓
CLI / Evaluation / Gradio Demo
```

核心模块：

- `src/config.py`：读取 YAML 配置和 `.env` 环境变量；
- `src/schemas.py`：定义法条、检索结果、回答、评估样本等数据结构；
- `src/data/`：民法典数据加载与预处理；
- `src/retrieval/`：embedding、FAISS 向量库、BM25 检索、hybrid 融合和检索器；
- `src/rag/`：prompt 模板、三种 RAG 策略编排、引用校验和回答自检；
- `src/llm/`：统一 LLM HTTP client；
- `src/evaluation/`：评估指标、批量运行、聚合统计和报告导出；
- `app/demo.py`：Gradio demo。

## 5. 数据来源

项目使用《中华人民共和国民法典》公开文本作为检索语料。当前原始文件位于：

- `docs/中华人民共和国民法典_20200528.docx`
- `docs/中华人民共和国民法典_20200528.pdf`

预处理流程以 DOCX 文件为主要解析来源，因为 DOCX 更容易稳定保留条文结构。处理后的法条数据写入：

- `data/processed/civil_code_articles.json`
- `data/processed/civil_code_articles.csv`

当前预处理结果为 1260 条法条级记录，关键检查包括第一条、第四百六十九条、第一千二百六十条等边界法条。

## 6. 目录结构

```text
Civil_RAG/
├── AGENTS.md                 # 项目协作与开发规则
├── README.md                 # 项目说明
├── configs/                  # 非敏感配置
├── data/
│   ├── evaluation/           # evaluation set
│   ├── processed/            # 预处理输出（生成文件）
│   └── raw/                  # 原始数据（本地文件）
├── docs/                     # 系统设计、评估、demo 等文档
├── app/
│   └── demo.py               # Gradio demo
├── scripts/                  # 命令行入口
├── src/                      # 核心实现
│   ├── data/
│   ├── evaluation/
│   ├── llm/
│   ├── rag/
│   ├── retrieval/
│   └── utils/
└── tests/                    # 测试用例
```

## 7. 环境准备

建议使用已有 Python / Conda 环境，避免把虚拟环境提交到仓库。

```bash
pip install -r requirements.txt
cp .env.example .env
```

然后根据本地模型服务编辑 `.env`。

## 8. 配置说明

非敏感配置位于：

- `configs/default.yaml`
- `configs/dev.yaml`
- `configs/lab.yaml`

本地敏感配置只放在 `.env`，不要提交到 Git。常用环境变量包括：

- `LLM_PROVIDER`
- `LLM_BASE_URL`
- `LLM_MODEL_NAME`
- `LLM_API_KEY`
- `CIVIL_CODE_RAG_CONFIG_NAME`

API key、私有 base URL、token、模型权重、本地绝对路径都不应写入源码、README 或 docs。

当前项目支持通过 `.env` / config 切换不同模型服务。开发阶段可以临时接入外部 API 作为生成模型，正式展示时可以切换为本地或实验环境中的 OpenAI-compatible 模型 API。

## 9. 数据预处理

```bash
python scripts/01_preprocess.py
```

输出文件：

- `data/processed/civil_code_articles.json`
- `data/processed/civil_code_articles.csv`

## 10. 向量库构建

```bash
python scripts/02_build_vectorstore.py
```

输出文件：

- `outputs/vectorstore/civil_code.faiss`
- `outputs/vectorstore/civil_code_articles.json`
- `outputs/vectorstore/civil_code_metadata.json`

默认 embedding 模型和检索模式在 `configs/default.yaml` 中配置。当前默认值为：

```yaml
retrieval:
  mode: dense
  embedding_model_name: BAAI/bge-small-zh-v1.5
```

`mode` 可设置为 `dense`、`bm25` 或 `hybrid`：

- `dense`：使用 embedding + FAISS 检索，适合语义相近但词面不完全一致的问题；
- `bm25`：使用轻量词面检索，不依赖额外分词库，适合作为可解释 lexical baseline；
- `hybrid`：分别取 dense 和 BM25 候选，并通过 RRF 融合排序，用于提升召回鲁棒性。

## 11. 单条问题运行

Prompt-only：

```bash
python scripts/03_run_single_query.py --question "口头约定的合同有效吗？" --strategy prompt_only
```

Basic RAG：

```bash
python scripts/03_run_single_query.py --question "口头约定的合同有效吗？" --strategy basic_rag --top-k 5
```

Structured RAG：

```bash
python scripts/03_run_single_query.py --question "口头约定的合同有效吗？" --strategy structured_rag --top-k 5
```

指定检索模式：

```bash
python scripts/03_run_single_query.py --question "口头约定的合同有效吗？" --strategy structured_rag --retrieval-mode dense --top-k 5
python scripts/03_run_single_query.py --question "口头约定的合同有效吗？" --strategy structured_rag --retrieval-mode bm25 --top-k 5
python scripts/03_run_single_query.py --question "口头约定的合同有效吗？" --strategy structured_rag --retrieval-mode hybrid --top-k 5
```

单条问题脚本会在模型回答后输出“引用校验 / 回答自检”摘要，包括回答中引用法条总数、受本次检索支持的引用数量、未由本次检索支持的引用数量、不存在法条数量，以及格式和安全边界 warning。

## 12. Evaluation 运行

项目提供两个 evaluation 文件：

- `data/evaluation/eval_questions_sample.json`：小规模开发样本，用于快速检查流程；
- `data/evaluation/eval_questions.json`：完整验证集，用于比较三种策略。

验证 evaluation set：

```bash
python scripts/validate_eval_set.py
```

小规模检查：

```bash
python scripts/04_run_evaluation.py --limit 1 --strategies structured_rag --top-k 3
```

指定检索模式进行小规模评估：

```bash
python scripts/04_run_evaluation.py --limit 3 --strategies structured_rag --retrieval-mode hybrid --top-k 5
```

使用完整验证集进行小批量评估：

```bash
python scripts/04_run_evaluation.py --questions data/evaluation/eval_questions.json --limit 10 --strategies prompt_only basic_rag structured_rag --top-k 5
```

使用完整验证集运行三种策略：

```bash
python scripts/04_run_evaluation.py --questions data/evaluation/eval_questions.json --strategies prompt_only basic_rag structured_rag --top-k 5
```

默认样本运行：

```bash
python scripts/04_run_evaluation.py
```

输出文件：

- `outputs/evaluation_results/predictions.json`
- `outputs/evaluation_results/metrics_by_question.csv`
- `outputs/evaluation_results/metrics_by_strategy.csv`
- `outputs/evaluation_results/metrics_by_scenario.csv`
- `outputs/evaluation_results/metrics_by_strategy_and_scenario.csv`
- `outputs/evaluation_results/evaluation_report.md`，由 `scripts/05_generate_report.py` 基于已有 evaluation 输出生成
- `outputs/evaluation_results/eval_set_summary.md`，由 `scripts/validate_eval_set.py` 生成

已实现指标：

- Top-1 Article Hit Rate
- Top-3 Article Recall
- Top-5 Article Recall
- Cited Article Accuracy
- Hallucinated Article Rate
- Invalid Citation Count
- Unsupported Citation Count
- Answer Check Passed
- Answer Warning Count
- Format Completeness
- Disclaimer Inclusion Rate
- Average Latency

生成中文 Markdown evaluation 报告：

```bash
python scripts/05_generate_report.py
```

报告生成脚本不调用模型，也不重新运行 evaluation；它只读取已有 `predictions.json`、`metrics_by_question.csv` 和 `metrics_by_strategy.csv`，并补充生成 scenario-level 与 strategy + scenario 聚合指标。

## 13. Demo 启动

```bash
python app/demo.py
```

Demo 提供：

- 单策略问答；
- 三策略并排对比；
- dense / BM25 / hybrid 检索模式选择；
- top-k 检索数量选择；
- 检索法条展示；
- 引用校验 / 回答自检展示；
- 回答、模型名称和延迟信息展示；
- 内置示例问题。

默认 host、port、share 等设置来自 `configs/default.yaml`，也可以通过环境变量覆盖。

## 14. 三种策略说明

### 14.1 Prompt-only Baseline

不向模型提供检索上下文，直接根据用户问题生成回答。该策略用于观察无检索约束下可能出现的泛化回答、缺少依据或编造法条风险。

### 14.2 Basic RAG

先检索 top-k 民法典法条，再把检索结果作为上下文传入模型。该策略强调“回答应基于检索证据”，但输出结构相对自由。

### 14.3 Structured RAG

在 Basic RAG 的基础上使用固定结构 prompt，要求模型按以下栏目回答：

- 【相关民法典条文】
- 【通俗解释】
- 【适用边界】
- 【免责声明】

该策略更适合项目展示和结果评估，因为输出结构稳定、证据位置清晰、安全边界更明确。

## 15. 输出示例

以问题“口头约定的合同有效吗？”为例，Structured RAG 预期输出会包含：

```text
【相关民法典条文】
- 《中华人民共和国民法典》第四百六十九条：当事人订立合同，可以采用书面形式、口头形式或者其他形式。

【通俗解释】
口头约定在民法典中可以成为合同形式之一。是否有效还需要结合主体资格、意思表示、内容是否合法等条件判断。

【适用边界】
如果法律、行政法规或者当事人约定要求采用书面形式，则不能仅凭一般口头约定简单判断。

【免责声明】
以上内容仅用于民法典条文检索和学习参考，不构成正式法律意见，具体争议应咨询专业人士。
```

实际回答取决于检索结果、模型配置和本地 API 状态。

## 16. 测试

```bash
pytest tests -q
```

当前测试覆盖包括：

- 配置加载；
- 民法典预处理；
- 检索与向量库，包括 dense、BM25 和 hybrid 检索模式；
- RAG prompt 与策略；
- LLM client 请求与错误处理；
- evaluation 指标和批量运行；
- demo 构建、检索法条展示与自检结果展示；
- README 关键命令和边界说明。

## 17. 推荐完整运行流程

从空输出目录开始，可以按下面顺序运行：

```bash
python scripts/01_preprocess.py
python scripts/02_build_vectorstore.py
python scripts/03_run_single_query.py --question "口头约定的合同有效吗？" --strategy structured_rag --top-k 5
python scripts/04_run_evaluation.py --questions data/evaluation/eval_questions.json --limit 10 --strategies prompt_only basic_rag structured_rag --top-k 5
python scripts/05_generate_report.py
python app/demo.py
```

如果只想确认代码没有破坏，可以运行：

```bash
pytest tests -q
```

## 18. 项目边界与免责声明

本系统只检索和解释民法典条文。本系统只用于民法典条文检索、解释和工程演示，不提供正式法律意见，不替代律师，不预测法院裁判结果。系统输出必须结合检索到的法条证据阅读；如果检索证据不足，应避免给出确定性结论。实际法律问题应咨询具备资质的专业人士。

## 19. 后续优化方向

- 继续中文化代码 docstring、注释和 demo 文案；
- 扩展 evaluation set 的场景覆盖和边界问题；
- 完善 qualitative case 导出，用于展示成功、失败和拒答案例；
- 优化检索失败时的 fallback 表达，减少无依据回答；
- 增加 README 中的截图或录屏说明，提升展示效果；
- 在不破坏可维护性的前提下改善 demo 页面布局。
