# Civil_RAG 系统设计说明

## 1. 设计目标

Civil_RAG 是一个面向《中华人民共和国民法典》的中文法律文本 RAG 系统。系统目标不是提供正式法律咨询，而是展示如何围绕固定法律文本构建可检索、可解释、可评估、可演示的工程项目。

系统需要做到：

- 从民法典原始文件中解析法条级记录；
- 基于法条记录构建本地向量知识库；
- 根据用户问题检索相关民法典条文；
- 将检索结果作为回答证据传入生成模型；
- 输出结构化、非权威性的通俗解释；
- 展示检索证据、适用边界和免责声明；
- 支持 Prompt-only、Basic RAG、Structured RAG 三种策略对比；
- 支持 CLI、evaluation pipeline 和 Gradio demo。

## 2. 系统边界

本系统是民法典条文检索与解释系统，不是正式法律咨询产品。

系统不负责：

- 判断案件胜诉或败诉；
- 替代律师意见；
- 处理刑事、行政、劳动仲裁等非民法典范围问题；
- 生成起诉状、律师函等正式法律文书；
- 编造不存在的法条、法条编号或法律依据；
- 在检索证据不足时给出确定性法律结论。

这些边界需要同时体现在 prompt、demo 文案、README、评估样本和回答格式中。

## 3. 数据流

```text
民法典 DOCX 原始文件
→ 法条解析与标准化
→ data/processed/civil_code_articles.json
→ embedding 模型向量化
→ FAISS 法条级向量库
→ 用户问题检索 top-k 法条
→ 策略 prompt 构建
→ LLM client 调用生成模型
→ 引用校验 / 回答自检
→ 结构化回答
→ CLI / evaluation / Gradio demo
```

## 4. 核心模块

### 4.1 配置层

相关文件：

- `src/config.py`
- `configs/default.yaml`
- `configs/dev.yaml`
- `configs/lab.yaml`
- `.env.example`

职责：

- 读取默认 YAML 配置；
- 根据配置名合并 dev / lab 覆盖配置；
- 读取 `.env` 中的本地环境变量；
- 将配置校验为 Pydantic Settings 对象；
- 保证 API key 等敏感值只来自环境变量，不写入源码或文档。

### 4.2 数据结构层

相关文件：

- `src/schemas.py`

职责：

- 定义民法典法条记录；
- 定义检索结果；
- 定义结构化回答；
- 定义 evaluation question 和 evaluation result；
- 定义引用校验结果和回答自检结果；
- 保证跨模块传递的数据结构稳定、可校验。

### 4.3 数据预处理层

相关文件：

- `src/utils/article_parser.py`
- `src/utils/chinese_number.py`
- `src/data/preprocess_civil_code.py`
- `src/data/load_articles.py`
- `scripts/01_preprocess.py`

职责：

- 读取民法典 DOCX；
- 识别编、章、节和条文结构；
- 将中文法条编号转换为整数；
- 输出法条级 JSON / CSV 文件；
- 对关键边界法条进行校验。

本层只负责数据解析和规范化，不负责检索、生成或法律推理。

### 4.4 检索层

相关文件：

- `src/retrieval/embedding_model.py`
- `src/retrieval/vectorstore.py`
- `src/retrieval/retriever.py`
- `src/retrieval/build_vectorstore.py`
- `scripts/02_build_vectorstore.py`

职责：

- 加载 SentenceTransformer embedding 模型；
- 将每条民法典法条格式化为索引文本；
- 构建并保存 FAISS index；
- 加载已持久化的向量库；
- 根据用户问题返回排序后的 `RetrievedArticle`；
- 对短中文法律问题使用少量透明 query expansion 和 lexical reranking。

检索层只返回法条证据，不生成法律解释，也不判断法律结论。

### 4.5 生成与策略层

相关文件：

- `src/rag/prompts.py`
- `src/rag/prompt_builder.py`
- `src/rag/strategies.py`
- `src/rag/citation_verifier.py`
- `src/rag/answer_checker.py`
- `src/llm/llm_client.py`
- `scripts/03_run_single_query.py`

职责：

- 维护系统边界 prompt；
- 将用户问题和检索法条格式化为模型消息；
- 实现三种策略；
- 通过统一 LLM client 调用模型服务；
- 生成后执行确定性引用校验和回答自检；
- 返回包含回答文本、检索法条、模型名、延迟和自检结果的结构化结果。

## 5. 三种策略设计

### 5.1 Prompt-only Baseline

不提供检索上下文，直接让模型回答用户问题。

用途：

- 观察模型在无检索约束时是否会泛化回答；
- 观察是否会编造法条编号；
- 作为 RAG 策略的对比基线。

约束：

- prompt 明确提示模型没有检索到民法典上下文，不能编造具体法条编号。

### 5.2 Basic RAG

流程：

```text
用户问题 → embedding → FAISS 检索 → 法条上下文 → LLM 回答
```

特点：

- 模型可以看到检索法条；
- 输出结构相对自由；
- 适合观察“有证据但无强格式约束”的回答效果。

### 5.3 Structured RAG

流程与 Basic RAG 相同，但 prompt 强制固定输出栏目：

- 【相关民法典条文】
- 【通俗解释】
- 【适用边界】
- 【免责声明】

特点：

- 结构稳定；
- 检索证据位置清晰；
- 更容易做格式完整性和免责声明指标统计；
- 更适合 demo 展示和简历项目说明。

## 6. 法条记录 Schema

每条法条记录包含：

- `article_id`：稳定法条 ID；
- `law_name`：法律名称；
- `book`：编；
- `chapter`：章；
- `section`：节；
- `article_number`：中文法条编号，例如“第四百六十九条”；
- `article_number_int`：整数法条编号；
- `article_text`：法条正文；
- `metadata`：扩展元数据。

该 schema 用于预处理输出、向量库构建、检索结果转换和 evaluation 对齐。

## 7. 运行时引用校验与回答自检

相关文件：

- `src/rag/citation_verifier.py`
- `src/rag/answer_checker.py`
- `src/rag/strategies.py`

引用校验规则：

- 从回答文本中抽取形如“第四百六十九条”的民法典法条编号；
- 对照 `data/processed/civil_code_articles.json` 判断法条是否真实存在；
- 对 Basic RAG 和 Structured RAG，进一步检查引用是否来自本次 `retrieved_articles`；
- `invalid_citations` 表示民法典中不存在的法条；
- `unsupported_citations` 表示民法典中存在、但未出现在本次检索上下文中的法条；
- `supported_citations` 表示存在且来自本次检索上下文的法条；
- Prompt-only 没有检索上下文，因此只检查 invalid citations，不强行计算 unsupported citations。

回答自检规则：

- Structured RAG 是否包含四个固定栏目；
- 是否包含可识别免责声明；
- 是否出现胜诉保证或确定性诉讼结果表达；
- 是否出现正式法律意见表达；
- 是否存在 invalid 或 unsupported citation。

第一版只把自检结果作为 warning 附加到回答 payload 中，不自动重写模型回答，也不调用 LLM judge。

## 8. Evaluation 设计

相关文件：

- `data/evaluation/eval_questions_sample.json`
- `data/evaluation/eval_questions.json`
- `src/evaluation/metrics.py`
- `src/evaluation/run_evaluation.py`
- `scripts/04_run_evaluation.py`
- `scripts/validate_eval_set.py`

评估目标：

- 检查检索是否召回 gold articles；
- 检查回答引用是否来自检索上下文；
- 检查 Structured RAG 输出栏目是否完整；
- 检查回答是否包含免责声明；
- 记录不同策略的延迟和失败样本。

评估指标是工程指标，不代表法律正确性或法律适用结论。

## 9. Demo 设计

相关文件：

- `app/demo.py`
- `docs/demo_plan.md`

Demo 目标：

- 展示用户问题输入；
- 展示策略选择；
- 展示检索到的法条；
- 展示模型回答；
- 展示引用校验和回答自检 warning；
- 对比三种策略的输出差异；
- 强调系统边界和免责声明。

Demo 依赖：

- 已构建的 `outputs/vectorstore/`；
- 正确配置的 `.env` 模型服务；
- 可访问的本地或远程 LLM API。

## 10. 当前实现状态

已实现：

- 项目基础结构；
- 民法典 DOCX 预处理；
- 法条级 JSON / CSV 输出；
- FAISS 向量库构建与加载；
- 检索器；
- 统一 LLM client；
- Prompt-only / Basic RAG / Structured RAG；
- 单条问题 CLI；
- 运行时引用校验和回答自检；
- 批量 evaluation；
- Gradio demo；
- pytest 测试。

## 11. 主要风险与后续工作

- README、docs 和代码注释仍需继续中文化；
- evaluation set 需要持续检查 gold articles 是否真实存在；
- query expansion 规则应保持少量、透明、可解释，避免隐式注入非来源法律内容；
- demo 依赖本地向量库和模型服务，演示前需要完成启动检查；
- 模型 API 调用失败时应保留可读错误，不应伪造回答；
- 后续优化应优先提升稳定性、可复现性和展示清晰度，而不是引入复杂无关功能。
