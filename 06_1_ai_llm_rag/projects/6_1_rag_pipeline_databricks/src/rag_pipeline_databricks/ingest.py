from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_jsonl_documents(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def chunk_documents(
    docs: list[dict[str, Any]],
    chunk_size: int,
    chunk_overlap: int,
) -> list[dict[str, Any]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks: list[dict[str, Any]] = []
    for doc in docs:
        text_chunks = splitter.split_text(doc["text"])
        for idx, chunk_text in enumerate(text_chunks):
            chunks.append(
                {
                    "doc_id": doc["doc_id"],
                    "chunk_id": f"{doc['doc_id']}_{idx}",
                    "source": doc.get("source", "unknown"),
                    "chunk_text": chunk_text,
                }
            )
    return chunks


def write_raw_docs_to_delta(spark: Any, docs: list[dict[str, Any]], table_name: str) -> None:
    df = spark.createDataFrame(docs)
    df.write.format("delta").mode("overwrite").saveAsTable(table_name)


def write_chunks_to_delta(spark: Any, chunks: list[dict[str, Any]], table_name: str) -> None:
    df = spark.createDataFrame(chunks)
    df.write.format("delta").mode("overwrite").saveAsTable(table_name)
