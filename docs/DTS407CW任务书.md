# Hermes 项目开发任务书

## 项目名称

**基于民法典的日常民事法律条文检索与解释系统**

英文题目：**A RAG-based Civil Code Article Retrieval and Explanation System for Everyday Civil Law Questions**

---

## 1. 项目背景

本项目是 DTS407TC A2 Group Project，主题是 **Designing and Evaluating a Domain-Specific Large Model System**。项目目标不是单纯训练一个模型，而是围绕一个明确的真实任务，设计、实现并评估一个完整的领域特定大模型系统。

本项目选择的任务是：

> 基于《中华人民共和国民法典》全文，构建一个面向日常民事法律问题的 RAG 系统。系统根据用户问题检索相关民法典条文，并生成包含“相关法条、通俗解释、适用边界、免责声明”的结构化回答。

本系统不是正式法律咨询系统，不判断案件胜诉或败诉，不替代律师意见，不处理刑事、行政、劳动仲裁等非民法典范围的问题。系统只提供民法典条文检索和一般性解释。

---

## 2. 项目核心目标

Hermes 的开发目标是搭建一个完整、可运行、可评估、可演示的 RAG 项目工程。

系统最终应支持：

1. 民法典全文预处理；
2. 按“法条级别”构建知识库；
3. 使用 embedding model 对法条和用户问题进行向量化；
4. 使用 FAISS 或同类轻量向量库进行检索；
5. 通过统一 LLM client 调用生成模型；
6. 实现三种 modelling strategies：Prompt-only baseline、Basic RAG、Structured RAG；
7. 支持批量 quantitative evaluation；
8. 支持 qualitative case 导出；
9. 支持简单网页前端 live demo；
10. 输出可用于 report 和 PPT 的实验结果。

---

## 3. 当前开发环境说明

当前开发环境为：

```text
本设备 / 笔记本
WSL Linux 环境
Hermes 智能体
项目路径：/home/huanbai/project/civil_code_rag
```

Hermes 开发时必须注意：

1. 优先使用当前终端中已经激活的 Python / Conda / venv 环境进行代码运行、依赖安装和功能验证；
2. 不要在没有明确必要的情况下创建新的虚拟环境；
3. 在运行代码前先检查当前环境，例如：

```bash
python --version
which python
pip --version
```

4. 所有运行命令默认在项目根目录 `/home/huanbai/project/civil_code_rag` 下执行；
5. 如果依赖缺失，优先在当前激活环境中安装 `requirements.txt` 中的依赖；
6. 不要假设系统中一定存在其他 Python 环境；
7. 调试阶段先使用小样本，不要一开始进行大规模 evaluation 或大量 LLM 调用。

---

## 4. 开发与最终部署规划

本项目采用 **开发环境与最终演示环境分离** 的方式。

### 4.1 开发阶段

开发阶段在本设备 WSL 环境中完成，主要任务包括：

1. 项目工程结构搭建；
2. Python 代码开发；
3. 民法典数据预处理；
4. RAG pipeline 实现；
5. Prompt-only / Basic RAG / Structured RAG 策略实现；
6. evaluation 脚本实现；
7. 简单网页 demo 实现；
8. README 和运行说明编写。

由于实验室电脑存在网络限制，开发阶段不直接依赖实验室本地大模型。开发阶段可以使用可用的外部 LLM API 作为生成模型占位，用于验证工程流程、prompt、evaluation 和 demo。

开发阶段的外部 API 只作为 **临时 generator placeholder**，不作为最终系统依赖。

开发阶段流程为：

```text
Hermes / WSL 项目代码
→ 调用开发阶段可用的 LLM API
→ 验证 RAG 流程、prompt、evaluation 和 demo
```

### 4.2 最终演示阶段

最终演示环境为：

```text
实验室电脑
本地部署开源 7B / 8B 大语言模型
本地模型提供 HTTP API
项目代码迁移到实验室电脑运行
完成 final evaluation 和 live demo
```

最终系统结构为：

```text
项目代码
→ embedding model
→ FAISS 检索民法典法条
→ 调用实验室电脑本地开源 LLM API
→ 输出结构化法律解释
```

最终演示阶段应连接实验室本地部署的开源模型 API，而不是依赖开发阶段的外部 API。

---

## 5. 作业核心要求对齐

本项目必须满足：

1. 明确的 domain-specific task；
2. 不能做成 general chatbot；
3. 围绕至少一个 open-source large language model 构建最终系统；
4. 至少比较两种 modelling strategies；
5. 必须包含 quantitative evaluation 和 qualitative evaluation；
6. 需要可运行代码、report 支撑数据、PPT 支撑材料和 live demo。

本项目计划实现三种 modelling strategies：

### Strategy 1：Prompt-only Baseline

```text
用户问题 → LLM → 回答
```

不使用民法典检索，不提供 retrieved context，用于观察模型自身回答是否泛泛、是否编造法条、是否缺少边界。

### Strategy 2：Basic RAG

```text
用户问题
→ embedding
→ FAISS 检索 top-k 法条
→ 将法条加入 prompt
→ LLM 生成回答
```

使用民法典法条作为依据，用于验证 RAG 是否提升法条准确性并减少幻觉。

### Strategy 3：Structured RAG

```text
用户问题
→ 检索 top-k 法条
→ 使用结构化 prompt
→ LLM 生成固定格式回答
```

回答必须包含：

```text
【相关民法典条文】
【通俗解释】
【适用边界】
【免责声明】
```

Structured RAG 是 improved RAG strategy，用于提高输出完整性、demo 展示效果和伦理风险控制。

---

## 6. 项目任务边界

### 6.1 系统应该做的事情

系统应完成：

1. 接收用户输入的日常民事法律问题；
2. 从民法典知识库中检索相关法条；
3. 将检索到的法条作为 context 提供给 LLM；
4. 生成结构化回答；
5. 在回答中展示相关法条；
6. 用普通语言解释法条含义；
7. 提醒适用边界；
8. 明确加入非正式法律建议声明；
9. 支持不同 modelling strategies 的输出对比。

### 6.2 系统不应该做的事情

系统不应：

1. 声称提供正式法律意见；
2. 判断案件一定胜诉或败诉；
3. 替代律师；
4. 要求用户输入真实姓名、身份证号、住址、案号等敏感信息；
5. 处理刑事、行政、劳动仲裁等超出民法典范围的问题；
6. 编造不存在的法条；
7. 在没有检索依据时给出确定性结论；
8. 训练大模型；
9. 实现 LoRA，除非后续明确要求；
10. 把开发阶段外部 API 作为最终系统依赖。

这些边界需要体现在 prompt、README、demo 和 report 的 ethical analysis 中。

---

## 7. 数据来源与预处理要求

当前 `docs/` 文件夹中已有官方权威来源的民法典文件：

```text
docs/中华人民共和国民法典_20200528.docx
docs/中华人民共和国民法典_20200528.pdf
```

请优先使用 `docx` 作为文本解析来源，因为 docx 比 pdf 更容易解析；pdf 可作为核对来源。不要删除或覆盖 `docs/` 中的原始文档。

预处理目标：

```text
将民法典全文解析为 article-level 数据：
一条法条 = 一个基础 chunk
```

每条法条应保留：

```text
article_id
law_name
book
chapter
section
article_number
article_number_int
article_text
metadata
```

需要尽量识别：

```text
第一编 总则
第二编 物权
第三编 合同
第四编 人格权
第五编 婚姻家庭
第六编 继承
第七编 侵权责任
附则
各章
各节
各条
```

解析结果中法条数量应接近 1260 条。需要重点检查第一条、第四百六十九条、第一千二百六十条是否解析正确。

---

## 8. 配置管理要求

本项目是课程作业，不需要设计过度复杂的配置系统，但需要保持基本可维护性和可迁移性。

请采用以下方式：

1. 使用 `configs/default.yaml` 保存非敏感默认配置，例如数据路径、embedding 模型名、top-k、temperature、max tokens、vectorstore 路径、demo 端口；
2. 使用 `configs/dev.yaml` 保存开发环境的非敏感覆盖配置；
3. 使用 `configs/lab.yaml` 保存实验室最终演示环境的非敏感覆盖配置；
4. 使用 `.env.example` 作为环境变量模板，但不要填写真实密钥；
5. 使用本地 `.env` 保存本机环境变量，例如模型 API 地址、模型名、API key 等；
6. `.env` 必须加入 `.gitignore`，不应提交；
7. 使用 `src/config.py` 统一读取 yaml 配置和环境变量；
8. 其他模块不要直接读取环境变量或硬编码路径，应通过统一 `settings` 对象获取配置；
9. 不要把配置系统做得过度复杂，只需要满足开发阶段和实验室迁移阶段的基本切换即可。

---

## 9. 推荐项目结构

请按模块化工程结构开发，不要只写一个 notebook。

```text
civil_code_rag/
├── configs/
│   ├── default.yaml
│   ├── dev.yaml
│   └── lab.yaml
│
├── data/
│   ├── raw/
│   │   └── civil_code.txt
│   ├── processed/
│   │   ├── civil_code_articles.json
│   │   └── civil_code_articles.csv
│   └── evaluation/
│       ├── eval_questions.json
│       └── eval_questions_sample.json
│
├── src/
│   ├── config.py
│   ├── schemas.py
│   ├── data/
│   │   ├── preprocess_civil_code.py
│   │   └── load_articles.py
│   ├── retrieval/
│   │   ├── embedding_model.py
│   │   ├── build_vectorstore.py
│   │   ├── vectorstore.py
│   │   └── retriever.py
│   ├── llm/
│   │   └── llm_client.py
│   ├── rag/
│   │   ├── prompts.py
│   │   ├── prompt_builder.py
│   │   └── strategies.py
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── run_evaluation.py
│   │   └── qualitative_export.py
│   └── utils/
│       ├── chinese_number.py
│       ├── article_parser.py
│       └── io.py
│
├── app/
│   └── demo.py
│
├── scripts/
│   ├── 01_preprocess.py
│   ├── 02_build_vectorstore.py
│   ├── 03_run_single_query.py
│   ├── 04_run_evaluation.py
│   └── 05_launch_demo.py
│
├── outputs/
│   ├── vectorstore/
│   ├── predictions/
│   ├── evaluation_results/
│   └── qualitative_cases/
│
├── tests/
│   ├── test_preprocess.py
│   ├── test_retriever.py
│   ├── test_prompts.py
│   └── test_metrics.py
│
├── docs/
│   ├── DTS407CW任务书.md
│   ├── DTS407TC_A2.pdf
│   ├── 中华人民共和国民法典_20200528.docx
│   ├── 中华人民共和国民法典_20200528.pdf
│   ├── system_design.md
│   ├── evaluation_plan.md
│   └── demo_plan.md
│
├── .env.example
├── requirements.txt
├── README.md
└── AGENTS.md
```

---

## 10. 核心模块规划

### 10.1 数据预处理模块

目标：将民法典 docx / txt 解析为结构化法条数据。

要求：

1. 识别民法典的编、章、节、条；
2. 以“法条”为基本 chunk；
3. 保留法条编号、所属编章、正文内容；
4. 输出 JSON 和 CSV；
5. 法条数量应接近民法典实际条文数量；
6. 不允许把全文切成少数几个大段；
7. 不建议使用普通固定长度滑窗作为主要切分方式。

输出文件：

```text
data/processed/civil_code_articles.json
data/processed/civil_code_articles.csv
```

验收标准：

1. 能解析出 article-level 数据；
2. 每条 `article_text` 非空；
3. `article_number_int` 可用于排序和评估；
4. 第一条、第四百六十九条、第一千二百六十条解析正确；
5. 输出结果可被后续模块读取。

### 10.2 Embedding 与向量库模块

目标：将民法典法条转为向量，并构建本地向量数据库。

要求：

1. 使用中文或多语言 embedding model；
2. 支持将法条文本编码为向量；
3. 使用 FAISS 或其他轻量本地向量库；
4. 支持保存和加载 vectorstore；
5. 检索结果必须返回法条编号、正文、所属编章和分数；
6. 支持 top-k 参数配置。

推荐 embedding 模型：

```text
BAAI/bge-small-zh-v1.5
BAAI/bge-base-zh-v1.5
BAAI/bge-m3
```

第一版优先使用轻量模型，保证开发和 demo 稳定。

验收标准：

1. 能构建 FAISS index；
2. 能保存和加载 vectorstore；
3. 输入“口头合同有效吗”应能返回合同形式相关法条；
4. 输入“狗咬伤别人谁负责”应能返回侵权责任相关法条；
5. 检索结果包含 `article_number`、`article_text`、`book`、`chapter`、`score`。

### 10.3 LLM Client 模块

目标：封装统一的模型调用接口。

要求：

1. 当前开发阶段可以使用可用外部 API；
2. 最终实验室阶段切换为本地开源模型 API；
3. 业务逻辑不关心底层 provider；
4. 三种策略共用同一个 LLM client；
5. API 相关参数通过配置读取；
6. 不在代码中硬编码 key；
7. 记录 latency；
8. 对模型调用失败进行错误处理；
9. 调试时使用少量样本，避免不必要的大量调用。

### 10.4 RAG 策略模块

需要实现 Prompt-only baseline、Basic RAG、Structured RAG 三种策略。

Prompt-only baseline：

```text
用户问题 → LLM → 回答
```

要求：不检索民法典，直接调用 LLM，但仍需提示系统不是正式法律建议。

Basic RAG：

```text
用户问题 → 检索 top-k 法条 → 将法条作为 context → LLM 生成回答
```

要求：检索 top-k 法条，将法条作为 context，回答不得编造法条，能返回 retrieved articles。

Structured RAG：

```text
用户问题 → 检索 top-k 法条 → 使用结构化 prompt → LLM 生成固定格式回答
```

输出必须包含：

```text
【相关民法典条文】
【通俗解释】
【适用边界】
【免责声明】
```

验收标准：

1. `scripts/03_run_single_query.py` 可以选择三种策略运行；
2. Structured RAG 输出格式稳定；
3. Basic RAG 和 Structured RAG 能显示 retrieved articles；
4. 三种策略使用同一个 LLM client。

---

## 11. Evaluation 设计要求

Hermes 需要实现可批量运行的 evaluation pipeline。

### 11.1 Evaluation Set

评估集文件：

```text
data/evaluation/eval_questions.json
```

每条样本包含：

```text
question_id
question
scenario
gold_articles
difficulty
expected_behavior
```

开发初期先创建 10–20 条 sample questions，用于验证 pipeline。后续再扩展到 80–120 条。

推荐场景分布：

```text
合同：25 条
租赁 / 买卖：15 条
婚姻家庭：15 条
继承：10 条
侵权责任：20 条
人格权：10 条
超出范围 / 拒答：10 条
```

### 11.2 Quantitative Metrics

至少实现以下指标：

1. Top-1 Article Hit Rate；
2. Top-3 Article Recall；
3. Top-5 Article Recall；
4. Cited Article Accuracy；
5. Hallucinated Article Rate；
6. Format Completeness；
7. Disclaimer Inclusion Rate；
8. Average Latency。

指标应分别按 strategy 汇总，并输出 CSV：

```text
outputs/evaluation_results/metrics_by_strategy.csv
outputs/evaluation_results/metrics_by_question.csv
```

### 11.3 Qualitative Cases

Hermes 需要支持导出代表性案例，方便后续报告分析。

案例类型包括：

1. RAG 成功案例；
2. Prompt-only 失败案例；
3. Basic RAG 检索正确但解释不足案例；
4. Structured RAG 输出更完整案例；
5. 检索失败案例；
6. 多法条问题案例；
7. 超出范围问题案例；
8. 高风险法律问题案例。

输出目录：

```text
outputs/qualitative_cases/
```

---

## 12. Demo / 简单网页前端设计要求

为了提升 live demo 展示效果，项目需要实现一个简单网页前端。优先使用 **Gradio**；如果 Gradio 不适合，再考虑 Streamlit。不要实现复杂的 React 前后端分离系统，除非后续明确要求。

Demo 页面应包含两个主要模式。

### 12.1 Single Strategy Demo

功能：

1. 输入用户问题；
2. 选择 strategy：Prompt-only、Basic RAG、Structured RAG；
3. 设置 top-k；
4. 显示模型回答；
5. 显示检索到的民法典条文；
6. 显示响应时间。

### 12.2 Strategy Comparison Demo

功能：

1. 输入同一个用户问题；
2. 同时运行 Prompt-only、Basic RAG、Structured RAG；
3. 三列并排展示三种策略输出；
4. 展示 Basic RAG 和 Structured RAG 的 retrieved articles；
5. 用于 live demo 中突出不同 modelling strategies 的差异。

页面应内置示例问题：

```text
口头约定的合同有效吗？
别人未经我同意把我的照片放到广告里，可以吗？
我的狗咬伤别人，我需要承担责任吗？
没有遗嘱时遗产怎么分？
房东提前解除租房合同怎么办？
我这个案子法院一定会判我赢吗？
```

Demo 重点是展示系统能运行、RAG 能检索民法典条文、Structured RAG 输出更完整，以及系统能说明适用边界和免责声明。不要把开发重点放在复杂 UI、美化、登录系统或前后端架构上。

---

## 13. 开发阶段与最终阶段的切换要求

### 13.1 开发阶段

环境：

```text
本设备 WSL
Hermes
开发阶段可用 LLM API
```

目标：快速完成代码开发、验证整体 pipeline、验证 evaluation、验证 demo，不依赖实验室电脑网络，不要求本地模型已部署。

开发阶段应保证：只要开发阶段 LLM API 可用，项目 pipeline 就能完整跑通。

### 13.2 迁移阶段

当代码开发完成后，需要迁移到实验室电脑。

迁移要求：

1. 项目代码可直接复制；
2. 不依赖本设备绝对路径；
3. 所有路径通过配置管理；
4. 模型调用信息通过 `.env` 或配置文件管理；
5. README 说明如何修改配置；
6. 不提交 API key；
7. 不提交虚拟环境；
8. 不提交大模型权重。

迁移后主要修改：

```text
LLM_BASE_URL
LLM_MODEL_NAME
LLM_API_KEY 或本地无密钥配置
```

即可从开发阶段 API 切换到本地开源模型 API。

### 13.3 最终演示阶段

环境：

```text
实验室电脑
本地开源大模型
本地模型 API
项目代码
Gradio demo
```

目标：使用本地开源模型完成推理，使用民法典 RAG 知识库，展示三种策略对比，运行 prepared demo examples，展示 retrieved articles，展示系统边界和免责声明，支持 Q&A 解释系统设计。

---

## 14. 必须保留的运行命令

最终项目需要支持以下命令：

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 准备本地配置
cp .env.example .env

# 3. 预处理民法典
python scripts/01_preprocess.py

# 4. 构建向量库
python scripts/02_build_vectorstore.py

# 5. 单条问题测试
python scripts/03_run_single_query.py --question "口头约定的合同有效吗？" --strategy structured_rag --top-k 5

# 6. 批量评估
python scripts/04_run_evaluation.py

# 7. 启动 demo
python app/demo.py

# 8. 运行测试
pytest tests/
```

在执行这些命令前，请确认当前终端处于项目根目录，并使用当前已激活的 Python 环境。

---

## 15. README 要求

README 必须包含：

1. Project title；
2. Task definition；
3. System boundary；
4. Data source；
5. Modelling strategies；
6. Development environment；
7. Final deployment environment；
8. 配置文件说明；
9. Data preprocessing；
10. Vectorstore construction；
11. Single query running；
12. Evaluation running；
13. Demo launching；
14. Output files；
15. Ethical notice；
16. 不提交 API key、模型权重、虚拟环境、缓存文件的说明。

README 必须明确：

```text
Development-stage external API is only used as a temporary generator for engineering validation. The final demonstration is designed to use a locally deployed open-source LLM API on the lab computer.
```

README 还必须明确：

```text
This system only retrieves and explains Civil Code articles. It does not provide formal legal advice.
```

---

## 16. 开发顺序

请按以下阶段推进，不要一次性写完所有功能。

### 阶段 1：项目骨架

任务：

1. 检查当前项目目录；
2. 检查当前激活 Python 环境；
3. 创建推荐目录结构；
4. 创建 `configs/default.yaml`、`configs/dev.yaml`、`configs/lab.yaml`；
5. 创建 `.env.example`；
6. 创建 `requirements.txt`；
7. 创建 `README.md` 初稿；
8. 创建 `AGENTS.md`；
9. 创建 `src/config.py`；
10. 创建 `src/schemas.py`。

验收：项目结构完整，Python import 不报错，配置项可读取，schema 可正常实例化，README 能说明项目目标和运行流程。

### 阶段 2：民法典预处理

任务：解析 docx / pdf / txt，输出 article-level JSON 和 CSV，编写基本测试。

验收：能解析出接近 1260 条法条，每条法条有编号和正文，能识别所属编、章、节，能处理中文数字条号，输出结果可被后续模块读取。

### 阶段 3：Embedding 与 FAISS

任务：加载 embedding model，构建 vectorstore，实现 retriever，编写检索测试。

验收：能构建 FAISS index，能保存和加载 vectorstore，输入问题能返回相关法条，检索结果包含 article_number、article_text、score，top-k 可配置。

### 阶段 4：LLM Client 与三种策略

任务：实现统一 LLM client，实现 Prompt-only、Basic RAG、Structured RAG，实现单条 query 脚本，只使用少量问题验证，避免大量调用。

验收：单条 query 脚本可运行，三种策略均可运行，Basic RAG 能显示 retrieved articles，Structured RAG 能输出四个固定部分，三种策略共用同一 LLM client。

### 阶段 5：Evaluation

任务：创建 sample eval set，实现批量评估，实现 metrics，保存 predictions 和 metrics，默认只运行 sample evaluation。

验收：至少 10–20 条 sample questions 可批量运行，三种策略结果分别保存，`metrics_by_strategy.csv` 正常生成，包含 retrieval、citation、hallucination、format、latency 等指标，单条失败不影响整个评估继续运行。

### 阶段 6：Demo 与文档

任务：实现 Gradio demo，实现 Single Strategy Demo，实现 Strategy Comparison Demo，完善 README，编写 `docs/system_design.md`、`docs/evaluation_plan.md`、`docs/demo_plan.md`。

验收：demo 可启动，支持三种策略切换，支持三种策略并排对比，显示回答和检索法条，显示 latency，预设示例问题可用，README 能指导从零运行项目。

### 阶段 7：实验室迁移准备

任务：确保所有路径和模型参数通过配置读取，确保不依赖本设备绝对路径，确保可以切换到本地模型 API，确保 README 说明迁移方式。

验收：修改配置后能连接本地模型 API，不再依赖开发阶段 API，三种策略均可运行，evaluation 可在实验室环境中完成，demo 可在实验室电脑现场运行。

---

## 17. 开发禁忌

Hermes 开发过程中不要做以下事情：

1. 不要训练大模型；
2. 不要实现 LoRA；
3. 不要把 API key 写进任何文件；
4. 不要把具体 API 地址和 key 写死在代码里；
5. 不要把整个项目写成一个 notebook；
6. 不要把全部民法典直接塞进 prompt；
7. 不要做泛法律咨询；
8. 不要让系统判断胜诉或败诉；
9. 不要让系统编造法条；
10. 不要忽略 evaluation；
11. 不要只做 demo 不保存实验结果；
12. 不要提交模型权重、缓存、虚拟环境或无关中间文件；
13. 不要在没有必要的情况下创建新的 Python 环境；
14. 不要在调试阶段大量调用 LLM API；
15. 不要把开发重点放在复杂前端 UI 上。

---

## 18. 最终交付物要求

Hermes 开发完成后，项目应至少包含：

1. 可运行代码工程；
2. 民法典预处理脚本；
3. article-level 法条数据；
4. FAISS 向量库构建脚本；
5. 统一 LLM client；
6. Prompt-only / Basic RAG / Structured RAG 三种策略；
7. evaluation set sample；
8. 批量评估脚本；
9. evaluation 结果输出；
10. Gradio demo；
11. README；
12. AGENTS.md；
13. system_design.md；
14. evaluation_plan.md；
15. demo_plan.md。

---

## 19. 最终验收标准

项目最终应满足：

1. 在本设备 WSL 开发环境中，可使用当前激活 Python 环境运行完整 pipeline；
2. 迁移到实验室电脑后，修改配置即可连接本地模型 API；
3. 三种 modelling strategies 均可运行；
4. 民法典全文被解析为 article-level knowledge base；
5. FAISS 检索可返回相关法条；
6. Structured RAG 输出包含四个固定部分；
7. evaluation 可以生成指标结果；
8. qualitative cases 能导出；
9. demo 可以展示三种策略差异；
10. README 可以指导从零运行；
11. 最终项目设计不依赖开发阶段外部 API 完成 live demo。

---

## 20. 当前执行要求

请先从 **阶段 1：项目骨架** 开始执行。

具体要求：

1. 检查当前项目目录；
2. 检查当前激活 Python 环境；
3. 创建推荐目录结构；
4. 创建 `configs/default.yaml`、`configs/dev.yaml`、`configs/lab.yaml`；
5. 创建 `.env.example`；
6. 创建 `requirements.txt`；
7. 创建 `README.md` 初稿；
8. 创建 `AGENTS.md`；
9. 创建 `src/config.py`；
10. 创建 `src/schemas.py`；
11. 不要进入后续阶段，除非我确认。

完成阶段 1 后，请总结：

1. 已完成的文件和目录；
2. 当前环境检查结果；
3. 如何运行最小检查；
4. 发现的问题或风险；
5. 下一阶段建议。
