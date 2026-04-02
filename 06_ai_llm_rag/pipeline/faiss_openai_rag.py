"""FAISS + OpenAI RAG pipeline.

Environment variables:
- OPENAI_API_KEY (optional, required only for API mode)
- OPENAI_EMBEDDING_MODEL (optional, default: text-embedding-3-small)
- OPENAI_CHAT_MODEL (optional, default: gpt-4o-mini)
- RAG_USE_LOCAL_EMBEDDINGS (optional, set to "true" for testing without OpenAI quota)
"""

from __future__ import annotations

import argparse
import os
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from dotenv import load_dotenv
import faiss
import numpy as np

load_dotenv()

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

DEFAULT_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
DEFAULT_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
USE_LOCAL_EMBEDDINGS = os.getenv("RAG_USE_LOCAL_EMBEDDINGS", "false").lower() == "true"


@dataclass
class Chunk:
    source_id: str
    text: str
    metadata: Dict[str, str]


@dataclass
class RetrievalResult:
    chunk: Chunk
    score: float


def _local_embed(text: str, dim: int = 384) -> List[float]:
    """Generate a deterministic local embedding using TF-IDF-like approach."""
    tokens = re.findall(r"\w+", text.lower())
    if not tokens:
        return [0.0] * dim

    token_freq: Dict[str, int] = {}
    for token in tokens:
        token_freq[token] = token_freq.get(token, 0) + 1

    vocab = sorted(token_freq.keys())
    embedding = [0.0] * min(dim, len(vocab))
    for i, token in enumerate(vocab[:dim]):
        embedding[i] = math.sqrt(token_freq[token])

    norm = math.sqrt(sum(x * x for x in embedding))
    if norm > 0:
        embedding = [x / norm for x in embedding]
    else:
        embedding = [1.0 / math.sqrt(dim)] * dim

    return embedding + [0.0] * (dim - len(embedding))


def _local_generate_answer(question: str, context: str) -> str:
    """Generate a mock answer using context matching (no LLM call)."""
    context_lower = context.lower()
    question_lower = question.lower()

    lines = context.split("\n")
    best_match = ""
    best_score = 0

    for line in lines:
        if not line.strip():
            continue
        overlap = sum(1 for word in question_lower.split() if word in line.lower())
        if overlap > best_score:
            best_score = overlap
            best_match = line

    if best_match:
        return f"{best_match.strip()} [source:local-match]"
    return "Insufficient context to answer this question."


class FaissOpenAIRAG:
    def __init__(
        self,
        docs_path: str,
        chunk_size: int = 700,
        overlap: int = 120,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        chat_model: str = DEFAULT_CHAT_MODEL,
        use_local: bool = False,
    ) -> None:
        self.docs_path = Path(docs_path)
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.embedding_model = embedding_model
        self.chat_model = chat_model
        self.use_local = use_local or USE_LOCAL_EMBEDDINGS

        if not self.use_local and not OPENAI_AVAILABLE:
            raise RuntimeError("OpenAI not available. Install: pip install openai")

        if not self.use_local and OPENAI_AVAILABLE:
            self.client = OpenAI()
        else:
            self.client = None

        self.chunks: List[Chunk] = []
        self.index: faiss.IndexFlatIP | None = None
        self.vector_dim: int | None = None

    def build(self) -> None:
        documents = self._load_documents(self.docs_path)
        if not documents:
            raise ValueError(f"No documents found under: {self.docs_path}")

        for doc_id, content in documents.items():
            self.chunks.extend(self._chunk_document(doc_id, content))

        vectors = self._embed_texts([chunk.text for chunk in self.chunks])
        self.vector_dim = vectors.shape[1]

        index = faiss.IndexFlatIP(self.vector_dim)
        index.add(vectors)
        self.index = index

    def answer(self, question: str, top_k: int = 5) -> Dict[str, object]:
        if self.index is None:
            raise RuntimeError("Index is not built. Call build() first.")

        retrieved = self.retrieve(question, top_k=top_k)
        context = self._assemble_context(retrieved)
        answer = self._generate_answer(question, context)

        return {
            "question": question,
            "answer": answer,
            "retrieved": [
                {
                    "source_id": item.chunk.source_id,
                    "score": item.score,
                    "text": item.chunk.text,
                }
                for item in retrieved
            ],
            "context": context,
        }

    def retrieve(self, question: str, top_k: int = 5) -> List[RetrievalResult]:
        if self.index is None:
            raise RuntimeError("Index is not built. Call build() first.")

        query_vec = self._embed_texts([question])
        scores, indices = self.index.search(query_vec, top_k)

        results: List[RetrievalResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append(RetrievalResult(chunk=self.chunks[idx], score=float(score)))
        return results

    def _generate_answer(self, question: str, context: str) -> str:
        if self.use_local:
            return _local_generate_answer(question, context)

        if self.client is None:
            raise RuntimeError("OpenAI client not initialized")

        system_prompt = (
            "You are a retrieval-grounded assistant. Use only the provided context. "
            "If context is insufficient, say so. Include citations using "
            "[source:<document>#chunk-<n>] for each key claim."
        )

        response = self.client.chat.completions.create(
            model=self.chat_model,
            temperature=0,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Question:\n{question}\n\n"
                        f"Context:\n{context}\n\n"
                        "Return concise answer with citations."
                    ),
                },
            ],
        )

        return response.choices[0].message.content or ""

    def _assemble_context(self, retrieved: Sequence[RetrievalResult]) -> str:
        blocks: List[str] = []
        for item in retrieved:
            blocks.append(f"[source:{item.chunk.source_id}]\n{item.chunk.text}")
        return "\n\n".join(blocks)

    def _embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if self.use_local:
            embeddings = [_local_embed(text) for text in texts]
            matrix = np.array(embeddings, dtype="float32")
        else:
            if self.client is None:
                raise RuntimeError("OpenAI client not initialized")

            response = self.client.embeddings.create(
                model=self.embedding_model,
                input=list(texts),
            )
            matrix = np.array([row.embedding for row in response.data], dtype="float32")

        faiss.normalize_L2(matrix)
        return matrix

    def _load_documents(self, root: Path) -> Dict[str, str]:
        documents: Dict[str, str] = {}
        patterns = ("*.md", "*.txt")

        for pattern in patterns:
            for path in root.rglob(pattern):
                if not path.is_file():
                    continue
                doc_id = path.relative_to(root).as_posix()
                documents[doc_id] = path.read_text(encoding="utf-8", errors="ignore")

        return documents

    def _chunk_document(self, doc_id: str, content: str) -> List[Chunk]:
        if not content.strip():
            return []

        chunks: List[Chunk] = []
        start = 0
        chunk_num = 0

        while start < len(content):
            end = min(start + self.chunk_size, len(content))
            text = content[start:end]
            source_id = f"{doc_id}#chunk-{chunk_num}"
            chunks.append(
                Chunk(
                    source_id=source_id,
                    text=text,
                    metadata={"document": doc_id, "chunk": str(chunk_num)},
                )
            )
            if end == len(content):
                break
            start = max(end - self.overlap, start + 1)
            chunk_num += 1

        return chunks


def run_cli() -> None:
    parser = argparse.ArgumentParser(description="Run FAISS + OpenAI RAG query.")
    parser.add_argument("--docs", required=True, help="Path to folder with .md/.txt docs")
    parser.add_argument("--query", required=True, help="User question")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--chat-model", default=DEFAULT_CHAT_MODEL)
    parser.add_argument(
        "--use-local",
        action="store_true",
        help="Use local embeddings/generation (no OpenAI quota needed, for testing)",
    )
    args = parser.parse_args()

    rag = FaissOpenAIRAG(
        docs_path=args.docs,
        embedding_model=args.embedding_model,
        chat_model=args.chat_model,
        use_local=args.use_local,
    )
    rag.build()
    result = rag.answer(args.query, top_k=args.top_k)

    print("=== Answer ===")
    print(result["answer"])
    print("\n=== Retrieved ===")
    for item in result["retrieved"]:
        print(f"{item['source_id']} score={item['score']:.4f}")


if __name__ == "__main__":
    run_cli()
