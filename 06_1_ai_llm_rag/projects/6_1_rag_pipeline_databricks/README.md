# 6.1 RAG Pipeline on Databricks

## Overview
Build a Retrieval-Augmented Generation (RAG) pipeline on Databricks using LangChain and FAISS, with Delta Lake as the storage layer for source documents and embeddings.

## Ready-to-Run Project Layout

```text
6_1_rag_pipeline_databricks/
├─ configs/
│  └─ pipeline.yaml
├─ data/
│  └─ sample_documents.jsonl
├─ notebooks/
│  └─ 01_rag_pipeline_databricks.py
├─ src/
│  └─ rag_pipeline_databricks/
│     ├─ __init__.py
│     ├─ chain.py
│     ├─ config.py
│     ├─ evaluate.py
│     ├─ ingest.py
│     ├─ main.py
│     └─ vector_store.py
├─ tests/
│  └─ test_smoke.py
├─ .env.example
├─ pyproject.toml
├─ requirements.txt
└─ run_local.py
```

## Tech Stack
- LangChain
- FAISS
- Databricks
- Delta Lake
- MLflow

## Project Highlights
- Chunking and embedding generation
- Vector search using FAISS
- Retrieval to generation pipeline
- MLflow prompt tracking
- Delta Lake as document and embedding store

## Suggested Folder Structure
- `notebooks/` for experiments and exploration
- `src/` for reusable pipeline code
- `data/` for local sample datasets or references
- `configs/` for model and pipeline configuration

## Starter Checklist
- Define document ingestion and chunking strategy
- Select embedding model and index settings
- Implement retrieval and prompt template flow
- Track prompts and runs with MLflow
- Evaluate response quality with a small benchmark set

## Deliverable
A working Databricks-first RAG pipeline with reproducible retrieval and generation behavior.

## Quick Start (Local)

1. Create and activate your virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

3. Set your API key:

```bash
set OPENAI_API_KEY=your-key-here
```

4. Run the pipeline:

```bash
python run_local.py --config configs/pipeline.yaml --question "What is the return policy?"
```

5. Optional smoke tests:

```bash
pytest tests/test_smoke.py
```

## Quick Start (Databricks)

1. Import or open `notebooks/01_rag_pipeline_databricks.py` in Databricks.
2. Update the Databricks secret scope/key in the notebook.
3. Run cells in order.
4. Optional: persist raw docs and chunks to Delta tables (`rag.raw_documents`, `rag.document_chunks`).

## Notes

- `configs/pipeline.yaml` controls chunking, model names, and retrieval settings.
- The pipeline persists a local FAISS index at `data/faiss_index`.
- MLflow logs params, score, and final answer text during local runs.