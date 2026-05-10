# civil_code_rag

基于民法典的日常民事法律条文检索与解释系统。

英文题目：A RAG-based Civil Code Article Retrieval and Explanation System for Everyday Civil Law Questions

## 1. 项目简介

本仓库是 DTS407TC A2 Group Project 的代码工程。项目目标是构建一个面向日常民事法律问题的专用 RAG 系统：先从《中华人民共和国民法典》中检索相关法条，再生成结构化、非权威性的通俗解释。

本系统只用于检索和解释民法典条文，不提供正式法律意见。

## 2. 系统边界

系统应该完成：
- 检索 article-level 的民法典条文证据；
- 用通俗语言解释检索到的条文；
- 向用户展示检索到的法条；
- 在回答中明确使用边界和免责声明；
- 支持不同策略对比，方便课程报告分析。

系统不应该做：
- 不做通用聊天机器人；
- 不提供正式法律咨询；
- 不判断案件胜诉或败诉；
- 不编造法条编号或法律来源；
- 不主动索取敏感个人信息；
- 不把刑事、行政、劳动仲裁等问题当作民法典问题回答；
- 不训练大模型，不做 LoRA，除非后续明确要求。

## 3. 数据来源

民法典原始文件存放在 `docs/` 目录：
- `docs/中华人民共和国民法典_20200528.docx`
- `docs/中华人民共和国民法典_20200528.pdf`

当前预处理流程以 DOCX 文件作为主要解析来源，因为 DOCX 更容易稳定地解析出条文结构。不要修改 `docs/` 中的原始 brief、PDF、DOCX 文件。

## 4. 建模策略

项目实现三种策略：

1. Prompt-only Baseline
   - 用户问题 -> LLM 直接回答
   - 不提供检索上下文
   - 用于观察无检索情况下的幻觉、泛化回答和缺少证据的问题

2. Basic RAG
   - 用户问题 -> embedding -> FAISS 检索 -> 携带法条上下文调用 LLM
   - 会展示检索到的民法典条文

3. Structured RAG
   - 用户问题 -> 检索 -> 结构化 prompt -> 固定栏目回答
   - 要求回答包含：
     - 【相关民法典条文】
     - 【通俗解释】
     - 【适用边界】
     - 【免责声明】

## 5. 开发环境与最终演示环境

开发环境：
- WSL Linux
- 当前已激活的 Python / Conda 环境
- 开发调试阶段可以临时使用外部 LLM API 做工程验证

最终演示环境：
- 实验室电脑
- 本地部署的开源 7B / 8B LLM
- 本地模型 HTTP API
- 使用同一套项目代码，通过 `.env` / config 切换模型服务

开发阶段外部 API 只作为临时 generator 用于工程验证。最终展示设计为接入实验室电脑上的本地开源模型 API。

## 6. 配置方式

非敏感配置文件：
- `configs/default.yaml`
- `configs/dev.yaml`
- `configs/lab.yaml`

本地密钥和模型 endpoint 配置：
- 复制 `.env.example` 为 `.env`
- 在 `.env` 中填写本地值
- 不要提交 `.env`

常用 LLM 环境变量包括：
- `LLM_PROVIDER`
- `LLM_BASE_URL`
- `LLM_MODEL_NAME`
- `LLM_API_KEY`

API key 不应写入源码、README、docs 或任何提交文件。

## 7. 安装依赖

使用当前已激活环境。除非确有必要，不要新建虚拟环境。

```bash
pip install -r requirements.txt
cp .env.example .env
```

然后根据本地模型/API 情况编辑 `.env`。

## 8. 数据预处理

```bash
python scripts/01_preprocess.py
```

输出文件：
- `data/processed/civil_code_articles.json`
- `data/processed/civil_code_articles.csv`

当前解析结果：
- 1260 条 article-level 记录
- 关键检查包括：第一条、第四百六十九条、第一千二百六十条

## 9. 构建向量库

```bash
python scripts/02_build_vectorstore.py
```

输出文件：
- `outputs/vectorstore/civil_code.faiss`
- `outputs/vectorstore/civil_code_articles.json`
- `outputs/vectorstore/civil_code_metadata.json`

默认 embedding 模型在配置文件中指定。当前项目使用 FAISS 保存民法典条文向量索引。

## 10. 单问题运行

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

## 11. Evaluation 运行

项目提供两个 evaluation 文件：

- `data/evaluation/eval_questions_sample.json`：小规模开发样本，用于快速检查流程。
- `data/evaluation/eval_questions.json`：报告阶段使用的 100 条完整验证集，用于比较三种 modelling strategies。

运行报告阶段实验前，建议先验证完整验证集：

```bash
python scripts/validate_eval_set.py
```

小规模开发检查：

```bash
python scripts/04_run_evaluation.py --limit 1 --strategies structured_rag --top-k 3
```

使用完整验证集进行 pilot evaluation：

```bash
python scripts/04_run_evaluation.py --eval-path data/evaluation/eval_questions.json --limit 10 --strategies prompt_only basic_rag structured_rag --top-k 5
```

使用 100 条完整验证集进行报告阶段 evaluation：

```bash
python scripts/04_run_evaluation.py --eval-path data/evaluation/eval_questions.json --strategies prompt_only basic_rag structured_rag --top-k 5
```

默认样本运行：

```bash
python scripts/04_run_evaluation.py
```

输出文件：
- `outputs/evaluation_results/predictions.json`
- `outputs/evaluation_results/metrics_by_question.csv`
- `outputs/evaluation_results/metrics_by_strategy.csv`
- `outputs/evaluation_results/eval_set_summary.md`，由 `scripts/validate_eval_set.py` 生成

已实现指标：
- Top-1 Article Hit Rate
- Top-3 Article Recall
- Top-5 Article Recall
- Cited Article Accuracy
- Hallucinated Article Rate
- Format Completeness
- Disclaimer Inclusion Rate
- Average Latency

## 12. Demo 启动

```bash
python app/demo.py
```

Demo 提供：
- Single Strategy Demo
- Strategy Comparison Demo
- 策略选择器
- top-k 选择器
- 检索法条展示
- 模型与延迟信息展示
- 内置示例问题

默认 app host、port、share 等设置在 `configs/default.yaml` 中，也可以通过环境变量覆盖。

Strategy Comparison Demo 中，三种策略的回答会并排展示；下方 retrieved articles 只显示一列，优先展示 Structured RAG 的检索法条，避免 Basic RAG 和 Structured RAG 检索结果重复占据页面。

## 13. 输出目录

生成文件主要写入：
- `data/processed/`
- `outputs/vectorstore/`
- `outputs/predictions/`
- `outputs/evaluation_results/`
- `outputs/qualitative_cases/`

不要提交生成输出、缓存、模型权重、虚拟环境、本地密钥等无关文件。

## 14. 测试

```bash
pytest tests -q
```

当前测试覆盖包括：
- 配置加载；
- schema 验证；
- 民法典预处理；
- 检索与向量库；
- RAG 策略；
- evaluation 指标；
- demo 构建与 retrieved articles 展示。

## 15. 推荐完整运行流程

从空输出目录开始，可以按下面顺序运行：

```bash
python scripts/01_preprocess.py
python scripts/02_build_vectorstore.py
python scripts/03_run_single_query.py --question "口头约定的合同有效吗？" --strategy structured_rag --top-k 5
python scripts/04_run_evaluation.py --eval-path data/evaluation/eval_questions.json --limit 10 --strategies prompt_only basic_rag structured_rag --top-k 5
python app/demo.py
```

如果只想确认代码没有破坏，可以运行：

```bash
pytest tests -q
```

## 16. 伦理与免责声明

本系统用于课程作业、演示和信息检索。系统只检索和解释民法典条文，不提供正式法律意见，不替代律师，不预测法院裁判结果。实际法律问题应咨询具备资质的专业人士。
