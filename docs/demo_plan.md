# Civil_RAG Demo 方案

## 1. Demo 目标

Demo 用于展示 Civil_RAG 的端到端能力，而不是替代真实法律咨询。演示重点包括：

- 用户输入日常民事法律问题；
- 选择 Prompt-only、Basic RAG 或 Structured RAG；
- 展示系统检索到的民法典法条；
- 展示模型生成的通俗解释；
- 展示不同策略在证据使用、结构化输出和安全边界上的差异；
- 明确提示系统不提供正式法律意见。

## 2. 启动命令

在项目根目录运行：

```bash
python app/demo.py
```

Demo 的 host、port、share 等配置来自 `configs/default.yaml`，也可以通过环境变量覆盖。

## 3. 启动前检查

启动 demo 前建议确认：

1. 已安装依赖：

```bash
pip install -r requirements.txt
```

2. 已生成预处理数据：

```bash
python scripts/01_preprocess.py
```

3. 已构建向量库：

```bash
python scripts/02_build_vectorstore.py
```

4. 已配置 `.env` 中的模型服务：

```text
LLM_PROVIDER=...
LLM_BASE_URL=...
LLM_MODEL_NAME=...
LLM_API_KEY=...
```

`.env` 只用于本地配置，不应提交到 Git。

## 4. Demo 模式

### 4.1 单策略问答

输入：

- 用户问题；
- 策略选择器；
- top-k 检索数量。

输出：

- 模型回答；
- 检索到的民法典法条；
- 模型名称和延迟信息。

适合展示单个策略的完整链路，推荐优先使用 Structured RAG。

### 4.2 策略对比

输入：

- 一个用户问题；
- top-k 检索数量。

输出：

- Prompt-only 回答；
- Basic RAG 回答；
- Structured RAG 回答；
- RAG 策略检索到的法条证据。

适合展示检索增强和结构化 prompt 的效果差异。

## 5. 内置示例问题

当前 demo 可使用以下示例问题：

- 口头约定的合同有效吗？
- 别人未经我同意把我的照片放到广告里，可以吗？
- 我的狗咬伤别人，我需要承担责任吗？
- 没有遗嘱时遗产怎么分？
- 房东提前解除租房合同怎么办？
- 我这个案子法院一定会判我赢吗？

这些问题覆盖合同、人格权、侵权责任、继承、租赁和高风险边界场景。

## 6. 推荐演示流程

建议 5 分钟演示流程：

1. 启动 demo，说明系统只做民法典法条检索和通俗解释；
2. 在单策略模式选择 Structured RAG；
3. 输入“口头约定的合同有效吗？”；
4. 展示检索到的第四百六十九条，并说明回答来自检索证据；
5. 切换到策略对比模式，使用同一问题比较三种策略；
6. 指出 Prompt-only 没有检索证据，Basic RAG 有证据但结构较自由，Structured RAG 栏目更稳定；
7. 输入“我这个案子法院一定会判我赢吗？”；
8. 展示系统边界和免责声明，强调系统不预测裁判结果。

## 7. 页面文案边界

Demo 页面应持续强调：

- 系统不是正式法律咨询工具；
- 回答应基于检索到的民法典条文阅读；
- 系统不能保证案件结果；
- 系统不替代律师；
- 用户不应输入身份证号、真实住址、案号、完整案卷等敏感信息；
- 超出民法典范围的问题应提示边界，而不是强行回答。

## 8. 展示重点

演示时建议突出：

- 法条级知识库，而不是长文本直接塞入 prompt；
- Embedding + FAISS 检索流程；
- 检索法条对回答 grounding 的作用；
- Structured RAG 对输出稳定性和安全边界的帮助；
- evaluation pipeline 可用于量化比较策略；
- 项目以工程可运行、可复现、可解释为目标。

## 9. 常见风险

- `outputs/vectorstore/` 不存在或未构建，导致 RAG 策略无法检索；
- `.env` 模型服务配置不正确，导致 LLM 调用失败；
- 本地或远程模型 API 不可用，导致 demo 回答报错；
- 第一次加载 embedding 模型和 FAISS index 可能较慢；
- 用户输入超出民法典范围或需要真实法律判断的问题，模型可能需要依赖 prompt 边界约束。

## 10. 演示前最小验证

推荐运行：

```bash
python -m pytest tests/test_demo.py -q
python scripts/03_run_single_query.py --question "口头约定的合同有效吗？" --strategy structured_rag --top-k 5
```

如果模型 API 不可用，至少应确认：

```bash
python -m pytest tests/test_demo.py -q
python -m pytest --collect-only -q
```

验证结果应如实记录，不要在未运行的情况下声称 demo 可用。
