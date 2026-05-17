# Civil_RAG

Civil_RAG 是一个基于《中华人民共和国民法典》的中文法律条文检索与解释系统。项目目标不是提供正式法律咨询，而是展示如何围绕固定法律文本构建一个可运行、可复现、可评估、可演示的 RAG 工程项目。

系统核心流程是：先从民法典法条级知识库中检索相关条文，再将检索证据传入生成模型，输出带有法条引用、通俗解释、适用边界和免责声明的结构化回答。项目同时提供 retrieval-only evaluation、end-to-end evaluation、Gradio demo 和多轮检索实验，用于展示 RAG 系统设计与工程化能力。

重要边界：本系统仅用于民法典条文检索、学习和工程展示；不提供正式法律意见，不判断案件胜诉或败诉，不替代律师，也不应被用于真实案件决策。

## 1. 项目亮点

- 法条级知识库：将民法典整理为 article-level 记录，保留编、章、节、条号和正文，避免把整部法律直接塞入 prompt。
- 多检索模式：支持 dense retrieval、BM25 retrieval 和 dense + BM25 hybrid retrieval，便于对比语义召回与词面召回。
- Hybrid Retrieval：使用 RRF 融合 dense 与 BM25 候选，在当前 evaluation set 上相对 dense 有小幅检索收益。
- 三种 RAG 策略：支持 Prompt-only、Basic RAG、Structured RAG，用于对比无检索、基础检索增强和结构化输出。
- 引用校验：区分 supported citation、unsupported citation 和 invalid citation，减少“引用不存在法条”或“引用未检索法条”的风险。
- 回答自检：检查回答格式、免责声明、安全边界和高风险表达，辅助定位生成结果问题。
- 完整评估链路：包含 end-to-end evaluation、retrieval-only evaluation、hybrid 参数消融和 reranker 可行性实验。
- 可展示 Demo：提供 Gradio 页面，支持单策略问答、三策略对比、检索法条展示和回答自检结果展示。

## 2. 系统定位与边界

系统适合回答的问题：

- “口头约定的合同有效吗？”
- “租赁合同没有约定期限怎么办？”
- “买卖合同中标的物交付风险如何理解？”
- “人格权、物权、继承、婚姻家庭等民法典范围内的基础问题。”

系统不处理或不承诺处理：

- 不提供正式法律咨询；
- 不判断具体案件胜诉或败诉；
- 不生成起诉状、律师函等正式法律文书；
- 不主动索取身份证号、真实住址、案号等敏感信息；
- 不处理刑事、行政、劳动仲裁等超出民法典范围的问题；
- 不编造不存在的民法典条文；
- 不将模型输出视为已经验证的法律事实。

## 3. 技术栈

- Python 3.11
- Pydantic：核心数据结构与配置校验
- PyYAML / python-dotenv：配置文件和本地环境变量
- python-docx：解析民法典 DOCX
- SentenceTransformers：中文 embedding 模型
- FAISS：本地向量检索
- BM25：轻量词面检索实现
- Requests：OpenAI-compatible HTTP LLM client
- Pandas / CSV / JSON：评估结果与中间数据输出
- Gradio：本地交互式 demo
- Pytest：单元测试与回归检查

## 4. 系统架构

```text
民法典 DOCX / PDF 原始文本
        ↓
法条解析与标准化
        ↓
法条级知识库 Article Records
        ↓
┌──────────────────────────────┐
│ Retrieval Layer              │
│ - Dense: Embedding + FAISS    │
│ - BM25: 词面检索              │
│ - Hybrid: Dense + BM25 + RRF  │
└──────────────────────────────┘
        ↓
检索到的民法典法条证据
        ↓
┌──────────────────────────────┐
│ RAG Strategy Layer            │
│ - Prompt-only                 │
│ - Basic RAG                   │
│ - Structured RAG              │
└──────────────────────────────┘
        ↓
LLM Client 生成结构化回答
        ↓
引用校验 + 回答自检
        ↓
CLI / Evaluation / Gradio Demo
```

核心模块：

- `src/config.py`：统一读取 YAML 配置和 `.env` 环境变量；
- `src/schemas.py`：定义法条、检索结果、回答、评估样本等数据结构；
- `src/data/`：民法典数据加载、解析和预处理；
- `src/retrieval/`：embedding、FAISS、BM25、hybrid retrieval 和实验用 reranker；
- `src/rag/`：prompt 构建、RAG 策略、引用校验和回答自检；
- `src/llm/`：OpenAI-compatible / Responses API 风格的轻量 HTTP client；
- `src/evaluation/`：指标计算、批量评估、聚合统计和报告生成；
- `scripts/`：数据处理、向量库构建、单条问答、评估和实验脚本；
- `app/demo.py`：Gradio demo。

## 5. 检索模式说明

### 5.1 Dense Retrieval

Dense retrieval 使用中文 embedding 模型将用户问题和民法典法条向量化，并通过 FAISS 检索相似法条。它适合语义相近但词面不完全一致的问题。

### 5.2 BM25 Retrieval

BM25 retrieval 使用轻量词面匹配，不依赖生成模型。它适合作为 lexical baseline，也便于解释“为什么某些关键词会召回某些法条”。

### 5.3 Hybrid Retrieval

Hybrid retrieval 分别获取 dense 和 BM25 候选，再使用 Reciprocal Rank Fusion（RRF）融合排序。当前实验显示 hybrid 相比 dense 有小幅但稳定的检索收益；但提升幅度有限，不能夸大为显著提升。

当前默认 hybrid 参数为：

```yaml
dense_candidate_k: 20
bm25_candidate_k: 20
rrf_k: 60
```

Hybrid 参数消融实验显示该 baseline 在总体 Recall@5 上仍然最好，因此暂不建议修改默认 hybrid 参数。

## 6. RAG 策略说明

### 6.1 Prompt-only

不提供检索上下文，直接让模型回答。该策略用于观察无检索约束下的回答风险，例如泛化回答、依据不足或编造法条。

### 6.2 Basic RAG

先检索 top-k 民法典法条，再把检索结果作为上下文传入模型。该策略强调回答应基于检索证据，但输出结构相对自由。

### 6.3 Structured RAG

在 Basic RAG 基础上使用固定结构 prompt，要求回答包含：

- 相关民法典条文；
- 通俗解释；
- 适用边界；
- 免责声明。

Structured RAG 更适合 demo 和评估展示，因为输出结构更稳定，也更容易检查引用和安全边界。

## 7. Citation Verification 与 Answer Self-check

项目在模型生成回答后执行运行时检查：

- `supported_citations`：回答引用的法条存在于民法典中，且来自本次检索上下文；
- `unsupported_citations`：回答引用的法条存在于民法典中，但不在本次检索上下文中；
- `invalid_citations`：回答引用了民法典中不存在的法条；
- `answer_check`：检查回答是否包含必要结构、免责声明、风险表达和引用问题。

Prompt-only 没有检索上下文，因此引用校验只检查 invalid citations，不强行计算 unsupported citations。

这些检查是工程评估手段，不代表系统具备法律权威，也不能证明生成回答一定正确。

## 8. Evaluation Pipeline

项目包含两类评估：

### 8.1 End-to-end Evaluation

End-to-end evaluation 会运行检索、prompt 构建、LLM 调用、回答解析、引用校验和回答自检，用于观察完整系统表现。

注意：end-to-end evaluation 会受 LLM 服务稳定性、API 延迟、模型输出格式和网络状态影响，因此结果不只反映检索器质量。

运行示例：

```bash
python scripts/04_run_evaluation.py --questions data/evaluation/eval_questions.json --strategies prompt_only basic_rag structured_rag --top-k 5
python scripts/05_generate_report.py
```

### 8.2 Retrieval-only Evaluation

Retrieval-only evaluation 只评估检索器返回的法条编号是否命中 gold_articles，不调用 LLM，也不评价生成回答质量。

运行示例：

```bash
python scripts/06_run_retrieval_evaluation.py --eval-path data/evaluation/eval_questions.json --modes dense bm25 hybrid --top-k 10
```

核心指标：

- Top1 Hit Rate；
- Recall@5；
- Recall@10；
- MRR；
- 平均检索延迟。

### 8.3 Hybrid 参数消融

用于比较不同 `dense_candidate_k`、`bm25_candidate_k` 和 `rrf_k` 对 hybrid retrieval 的影响。

```bash
python scripts/07_run_hybrid_ablation.py --eval-path data/evaluation/eval_questions.json --top-k 10
```

### 8.4 Reranker 可行性实验

用于验证在 hybrid candidate generator 后增加轻量 reranker 是否能改善排序。当前只运行 lexical reranker，不默认接入主流程。

```bash
python scripts/08_run_reranker_evaluation.py --eval-path data/evaluation/eval_questions.json --top-k 10
```

## 9. 核心实验结果摘要

### 9.1 Retrieval-only Evaluation

Evaluation set：100 questions；参与检索召回计算：89；跳过超出范围问题：11。

| 检索模式 | Top1 | Recall@5 | Recall@10 | MRR | 平均延迟 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.5730 | 0.4625 | 0.5955 | 0.6690 | 3.81 ms |
| Dense | 0.5955 | 0.5674 | 0.6610 | 0.7146 | 11.97 ms |
| Hybrid | 0.6180 | 0.5805 | 0.6704 | 0.7340 | 14.34 ms |

谨慎结论：Hybrid 在 Top1、Recall@5、Recall@10 和 MRR 上均略高于 Dense，但提升幅度较小，应表述为“小幅收益”，不能夸大。

### 9.2 Hybrid Ablation

- baseline：`dense_candidate_k=20, bm25_candidate_k=20, rrf_k=60` 的总体 Recall@5 最高；
- 扩大候选池没有进一步提升总体 Recall@5；
- 买卖合同 Recall@10 和部分租赁指标有局部改善；
- 租赁和买卖合同仍是相对较弱场景；
- 当前不建议修改默认 hybrid 参数。

### 9.3 Reranker Feasibility

- Lexical reranker 总体低于 hybrid baseline；
- 买卖合同场景明显变差；
- 租赁场景有小幅局部改善，但不足以抵消总体下降；
- 不建议将 lexical reranker 接入主流程或默认启用；
- 可以保留 reranker 接口，后续尝试 cross-encoder zero-shot，但不建议当前阶段做 fine-tuning。

## 10. 数据与目录结构

数据来源为《中华人民共和国民法典》公开文本。当前原始文件位于：

- `docs/中华人民共和国民法典_20200528.docx`
- `docs/中华人民共和国民法典_20200528.pdf`

处理后的法条数据：

- `data/processed/civil_code_articles.json`
- `data/processed/civil_code_articles.csv`

目录结构：

```text
Civil_RAG/
├── AGENTS.md
├── README.md
├── configs/
├── data/
│   ├── evaluation/
│   ├── processed/
│   └── raw/
├── docs/
├── app/
│   └── demo.py
├── scripts/
├── src/
│   ├── data/
│   ├── evaluation/
│   ├── llm/
│   ├── rag/
│   ├── retrieval/
│   └── utils/
└── tests/
```

## 11. 环境准备

建议使用独立 Conda / Python 环境，不要将虚拟环境提交到仓库。

```bash
pip install -r requirements.txt
cp .env.example .env
```

根据本地模型服务编辑 `.env`。开发阶段可以临时接入外部 API 作为生成模型，正式展示时也可以切换为本地或实验环境中的 OpenAI-compatible 模型服务。敏感配置只允许放在 `.env`，不要写入 README、docs、源码或配置模板。

常用环境变量：

- `LLM_PROVIDER`
- `LLM_BASE_URL`
- `LLM_MODEL_NAME`
- `LLM_API_KEY`
- `CIVIL_CODE_RAG_CONFIG_NAME`

## 12. 运行步骤

### 12.1 数据预处理

```bash
python scripts/01_preprocess.py
```

### 12.2 构建向量库

```bash
python scripts/02_build_vectorstore.py
```

### 12.3 单条问题运行

```bash
python scripts/03_run_single_query.py --question "口头约定的合同有效吗？" --strategy structured_rag --retrieval-mode hybrid --top-k 5
```

### 12.4 End-to-end Evaluation

```bash
python scripts/04_run_evaluation.py --questions data/evaluation/eval_questions.json --limit 10 --strategies prompt_only basic_rag structured_rag --top-k 5
python scripts/05_generate_report.py
```

### 12.5 Retrieval-only Evaluation

```bash
python scripts/06_run_retrieval_evaluation.py --eval-path data/evaluation/eval_questions.json --modes dense bm25 hybrid --top-k 10
```

### 12.6 Hybrid 参数消融

```bash
python scripts/07_run_hybrid_ablation.py --eval-path data/evaluation/eval_questions.json --top-k 10
```

### 12.7 Reranker 可行性实验

```bash
python scripts/08_run_reranker_evaluation.py --eval-path data/evaluation/eval_questions.json --top-k 10
```

## 13. Demo 使用方式

启动 Gradio demo：

```bash
python app/demo.py
```

Demo 支持：

- 单策略问答；
- Prompt-only / Basic RAG / Structured RAG 并排对比；
- dense / BM25 / hybrid 检索模式选择；
- top-k 检索数量选择；
- 检索法条展示；
- 引用校验和回答自检展示；
- 内置示例问题。

推荐演示问题：

- 口头约定的合同有效吗？
- 租赁合同没有约定期限怎么办？
- 买卖合同中标的物交付后风险由谁承担？
- 刑事案件会怎么判？（用于展示超出民法典范围的边界处理）

## 14. 输出示例

以“口头约定的合同有效吗？”为例，Structured RAG 预期输出结构类似：

```text
【相关民法典条文】
- 《中华人民共和国民法典》第四百六十九条：当事人订立合同，可以采用书面形式、口头形式或者其他形式。

【通俗解释】
口头约定可以成为合同形式之一，但是否有效还需要结合主体资格、意思表示、内容是否合法等条件判断。

【适用边界】
如果法律、行政法规或者当事人约定要求采用书面形式，则不能仅凭一般口头约定简单判断。

【免责声明】
以上内容仅用于民法典条文检索和学习参考，不构成正式法律意见，具体争议应咨询专业人士。
```

实际回答会受检索结果、模型配置和 LLM 服务状态影响。

## 15. 测试

```bash
python -m pytest tests -q
```

当前测试覆盖：

- 配置加载；
- 民法典预处理；
- dense / BM25 / hybrid 检索；
- retrieval-only evaluation；
- hybrid 参数消融；
- reranker 接口与实验脚本；
- prompt 构建与 RAG 策略；
- 引用校验与回答自检；
- LLM client 请求与错误处理；
- demo 构建和 README 关键命令检查。

## 16. 项目边界与免责声明

本项目是一个法律文本 RAG 工程展示项目。本系统只检索和解释民法典条文，只用于民法典条文检索、解释和学习参考。系统输出不构成正式法律意见，不能替代律师建议，不能用于判断案件胜诉或败诉。对于真实法律争议，应咨询具备资质的专业人士。

## 17. 后续优化方向

- 补充更多定性案例，展示成功、失败、边界和拒答案例；
- 在不默认启用的前提下尝试 cross-encoder zero-shot reranker；
- 继续完善 README、docs 和 demo 截图说明；
- 扩展 evaluation set 的场景覆盖，尤其是租赁和买卖合同；
- 优化检索证据不足时的 fallback 表达；
- 保持项目轻量、可维护，不引入与展示目标无关的复杂功能。
