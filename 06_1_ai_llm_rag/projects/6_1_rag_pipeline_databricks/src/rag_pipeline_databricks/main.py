from __future__ import annotations

import argparse
import os
from pathlib import Path

import mlflow

from rag_pipeline_databricks.chain import ask_rag
from rag_pipeline_databricks.config import PipelineConfig
from rag_pipeline_databricks.evaluate import evaluate_response
from rag_pipeline_databricks.ingest import chunk_documents, load_jsonl_documents
from rag_pipeline_databricks.vector_store import build_faiss_store, persist_faiss_store


def run_pipeline(config_path: str, question: str) -> dict[str, object]:
    config = PipelineConfig.from_yaml(config_path)

    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY is not set.")

    docs = load_jsonl_documents(config.source_data_path)
    chunks = chunk_documents(docs, config.chunk_size, config.chunk_overlap)

    store = build_faiss_store(chunks, config.embedding_model)
    persist_faiss_store(store, config.faiss_index_path)

    mlflow.set_experiment(config.mlflow_experiment)
    with mlflow.start_run(run_name="rag_pipeline_run"):
        result = ask_rag(store, question, config.chat_model, config.top_k)
        score = evaluate_response(result, expected_keywords=["policy", "days"])

        mlflow.log_param("embedding_model", config.embedding_model)
        mlflow.log_param("chat_model", config.chat_model)
        mlflow.log_param("top_k", config.top_k)
        mlflow.log_metric("keyword_match_score", score["score"])
        mlflow.log_text(result["answer"], "answer.txt")

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Databricks-oriented RAG pipeline locally")
    parser.add_argument(
        "--config",
        default="configs/pipeline.yaml",
        help="Path to pipeline config YAML",
    )
    parser.add_argument(
        "--question",
        default="What is the return policy?",
        help="Question to ask the RAG pipeline",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Keep relative paths stable regardless of shell location.
    os.chdir(Path(__file__).resolve().parents[2])

    result = run_pipeline(args.config, args.question)
    print("Question:", result["question"])
    print("Answer:", result["answer"])


if __name__ == "__main__":
    main()
