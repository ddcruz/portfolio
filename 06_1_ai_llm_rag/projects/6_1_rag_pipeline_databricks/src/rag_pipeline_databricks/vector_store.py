from __future__ import annotations

from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings


def build_faiss_store(
    chunks: list[dict[str, str]],
    embedding_model: str,
) -> FAISS:
    docs = [
        Document(
            page_content=c["chunk_text"],
            metadata={
                "doc_id": c["doc_id"],
                "chunk_id": c["chunk_id"],
                "source": c["source"],
            },
        )
        for c in chunks
    ]

    embeddings = OpenAIEmbeddings(model=embedding_model)
    return FAISS.from_documents(docs, embeddings)


def persist_faiss_store(store: FAISS, path: str | Path) -> None:
    out_dir = Path(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    store.save_local(str(out_dir))


def load_faiss_store(path: str | Path, embedding_model: str) -> FAISS:
    embeddings = OpenAIEmbeddings(model=embedding_model)
    return FAISS.load_local(
        str(path),
        embeddings,
        allow_dangerous_deserialization=True,
    )
