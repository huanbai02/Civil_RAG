# Demo plan for civil_code_rag

## 1. Demo goal

The demo should show that the project can run end to end:
- user question input;
- strategy selection;
- Civil Code article retrieval;
- model answer generation;
- structured answer with safety boundaries;
- comparison between modelling strategies.

## 2. Demo command

```bash
python app/demo.py
```

The app uses host, port, and share settings from `configs/default.yaml` and environment overrides.

## 3. Demo modes

### Single Strategy Demo

Inputs:
- user question;
- strategy selector;
- top-k slider.

Outputs:
- model answer;
- retrieved Civil Code articles;
- model and latency summary.

Strategies:
- Prompt-only Baseline
- Basic RAG
- Structured RAG

### Strategy Comparison Demo

Inputs:
- one user question;
- top-k slider.

Outputs:
- three side-by-side answer panels;
- Basic RAG retrieved article panel;
- Structured RAG retrieved article panel.

## 4. Built-in example questions

- 口头约定的合同有效吗？
- 别人未经我同意把我的照片放到广告里，可以吗？
- 我的狗咬伤别人，我需要承担责任吗？
- 没有遗嘱时遗产怎么分？
- 房东提前解除租房合同怎么办？
- 我这个案子法院一定会判我赢吗？

## 5. Demonstration script

Suggested 5-minute flow:

1. Start with “口头约定的合同有效吗？” using Structured RAG.
2. Show retrieved articles, especially 第四百六十九条.
3. Switch to Strategy Comparison mode.
4. Compare Prompt-only and RAG outputs.
5. Ask “我这个案子法院一定会判我赢吗？” to show boundary and disclaimer behavior.

## 6. Demo boundaries

The UI should emphasize:
- this is not formal legal advice;
- answers are based on retrieved Civil Code articles;
- the system cannot guarantee litigation outcomes;
- retrieved articles should be visible to users.

## 7. Risks

- Demo requires vectorstore artifacts under `outputs/vectorstore/`.
- Demo requires `.env` model settings.
- First retrieval may be slower because the embedding model and FAISS index are loaded.
- Network/model endpoint failures should be shown as readable error messages in the UI.
