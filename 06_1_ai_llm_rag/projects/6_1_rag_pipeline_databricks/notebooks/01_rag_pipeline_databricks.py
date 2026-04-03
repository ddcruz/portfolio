# Databricks notebook source
# MAGIC %md
# MAGIC # 6.1 RAG Pipeline on Databricks

# COMMAND ----------
# MAGIC %pip install -U langchain langchain-openai langchain-community faiss-cpu mlflow pyyaml
# MAGIC dbutils.library.restartPython()

# COMMAND ----------
import os
import sys
from pathlib import Path
from typing import Any, cast

project_root = Path.cwd()
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from rag_pipeline_databricks.chain import ask_rag
from rag_pipeline_databricks.config import PipelineConfig
from rag_pipeline_databricks.ingest import chunk_documents, load_jsonl_documents, write_chunks_to_delta, write_raw_docs_to_delta
from rag_pipeline_databricks.vector_store import build_faiss_store, persist_faiss_store

dbutils = cast(Any, globals().get("dbutils"))
spark = cast(Any, globals().get("spark"))

if dbutils is None or spark is None:
    raise RuntimeError("This notebook must run in a Databricks environment.")

# COMMAND ----------
# Replace with your Databricks secret scope/key.
os.environ["OPENAI_API_KEY"] = dbutils.secrets.get(scope="my-scope", key="openai-api-key")

# COMMAND ----------
config = PipelineConfig.from_yaml("configs/pipeline.yaml")
docs = load_jsonl_documents(config.source_data_path)
chunks = chunk_documents(docs, config.chunk_size, config.chunk_overlap)

# COMMAND ----------
# Optional Delta Lake tables for lineage and reproducibility.
write_raw_docs_to_delta(spark, docs, "rag.raw_documents")
write_chunks_to_delta(spark, chunks, "rag.document_chunks")

# COMMAND ----------
store = build_faiss_store(chunks, config.embedding_model)
persist_faiss_store(store, config.faiss_index_path)

# COMMAND ----------
result = ask_rag(
    vector_store=store,
    question="What is the return policy?",
    chat_model=config.chat_model,
    top_k=config.top_k,
)

print(result["answer"])
