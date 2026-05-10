# System design notes for civil_code_rag

## 1. Project goal

Build a domain-specific retrieval and explanation system for everyday civil law questions grounded in the PRC Civil Code.

The system must:
- retrieve relevant Civil Code articles;
- generate structured explanations;
- display article evidence;
- remain within Civil Code scope;
- avoid turning into a general legal advice assistant.

## 2. System boundary

The system is an educational RAG system, not a formal legal consultation product. It does not judge case outcomes, does not promise victory or defeat, and does not replace lawyers.

## 3. Data flow

```text
DOCX Civil Code source
→ article-level parser
→ data/processed/civil_code_articles.json
→ embedding model
→ FAISS vector store
→ retriever
→ strategy prompt builder
→ LLM client
→ structured answer
→ CLI / evaluation / Gradio demo
```

## 4. Core modules

### Configuration

- `src/config.py`
- Loads YAML config and `.env` values.
- Keeps secrets out of source code.

### Schemas

- `src/schemas.py`
- Defines article, retrieval, answer, and evaluation data structures.

### Preprocessing

- `src/utils/article_parser.py`
- `src/data/preprocess_civil_code.py`
- Parses DOCX into 1260 article-level records.

### Retrieval

- `src/retrieval/embedding_model.py`
- `src/retrieval/vectorstore.py`
- `src/retrieval/retriever.py`
- Uses BAAI/bge-small-zh-v1.5 by default.
- Builds a FAISS index over article-level chunks.
- Uses small transparent query expansion and lexical reranking for short Chinese legal questions.

### Generation

- `src/llm/llm_client.py`
- `src/rag/prompts.py`
- `src/rag/prompt_builder.py`
- `src/rag/strategies.py`
- Supports Prompt-only, Basic RAG, and Structured RAG.

### Evaluation

- `src/evaluation/metrics.py`
- `src/evaluation/run_evaluation.py`
- Computes retrieval, citation, format, disclaimer, and latency metrics.

### Demo

- `app/demo.py`
- Gradio UI with Single Strategy Demo and Strategy Comparison Demo.

## 5. Article record schema

Each article record includes:
- article_id
- law_name
- book
- chapter
- section
- article_number
- article_number_int
- article_text
- metadata

## 6. Strategy design

### Prompt-only Baseline

No retrieved Civil Code context is provided. This baseline is useful for observing hallucinated article citations and broad unsupported answers.

### Basic RAG

Retrieves top-k article records and asks the model to answer based on those records.

### Structured RAG

Retrieves top-k article records and requires the model to output:
- 【相关民法典条文】
- 【通俗解释】
- 【适用边界】
- 【免责声明】

## 7. Current implementation status

Implemented:
- project skeleton;
- Civil Code preprocessing;
- FAISS retrieval;
- LLM client;
- three strategies;
- sample evaluation pipeline;
- Gradio demo.

## 8. Risks and follow-up work

- Evaluation set is still a small development sample and should be expanded.
- Query expansion rules are intentionally small; they should be reported as retrieval engineering choices.
- Final lab deployment must switch from development API to local open-source model API via `.env`.
- Demo depends on working vectorstore files and model API configuration.
