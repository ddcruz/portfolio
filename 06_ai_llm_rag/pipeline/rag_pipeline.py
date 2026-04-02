"""
Minimal retrieval-augmented generation (RAG) pipeline example.

This script demonstrates:
- document chunking
- lightweight lexical embedding
- cosine similarity retrieval
- prompt assembly with citations

It is intentionally dependency-light so the workflow is easy to read and adapt.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Dict, Iterable, List, Tuple


@dataclass
class Chunk:
    doc_id: str
    text: str
    metadata: Dict[str, str]


def chunk_text(doc_id: str, text: str, chunk_size: int = 450, overlap: int = 80) -> List[Chunk]:
    chunks: List[Chunk] = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        part = text[start:end]
        chunks.append(
            Chunk(
                doc_id=doc_id,
                text=part,
                metadata={"source": doc_id, "start": str(start), "end": str(end)},
            )
        )
        if end == len(text):
            break
        start = end - overlap

    return chunks


def tokenize(text: str) -> List[str]:
    return [token.strip(".,:;!?()[]{}\"'`").lower() for token in text.split() if token.strip()]


def embed(text: str) -> Dict[str, float]:
    # Simple term-frequency vector for a transparent, no-dependency demo.
    vector: Dict[str, float] = {}
    for token in tokenize(text):
        vector[token] = vector.get(token, 0.0) + 1.0
    return vector


def cosine_similarity(a: Dict[str, float], b: Dict[str, float]) -> float:
    if not a or not b:
        return 0.0

    dot = sum(a.get(key, 0.0) * b.get(key, 0.0) for key in a.keys())
    a_norm = sqrt(sum(value * value for value in a.values()))
    b_norm = sqrt(sum(value * value for value in b.values()))

    if a_norm == 0.0 or b_norm == 0.0:
        return 0.0

    return dot / (a_norm * b_norm)


def build_index(chunks: Iterable[Chunk]) -> List[Tuple[Chunk, Dict[str, float]]]:
    return [(chunk, embed(chunk.text)) for chunk in chunks]


def retrieve(query: str, index: List[Tuple[Chunk, Dict[str, float]]], top_k: int = 4) -> List[Tuple[Chunk, float]]:
    query_vec = embed(query)
    scored = []
    for chunk, vec in index:
        scored.append((chunk, cosine_similarity(query_vec, vec)))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]


def assemble_context(results: List[Tuple[Chunk, float]]) -> str:
    blocks = []
    for chunk, score in results:
        blocks.append(f"[source:{chunk.doc_id} score={score:.3f}]\n{chunk.text}")
    return "\n\n".join(blocks)


def build_prompt(system_prompt: str, question: str, context: str) -> str:
    return (
        f"{system_prompt}\n\n"
        f"Question:\n{question}\n\n"
        f"Retrieved context:\n{context}\n\n"
        "Answer with citations in [source:<id>] format."
    )


def demo() -> None:
    docs = {
        "policy-handbook-2026": (
            "Expense approvals require manager sign-off for purchases above $250. "
            "Laptop replacement cycle is 36 months unless security exception is approved. "
            "Travel reimbursements must be submitted within 30 days."
        ),
        "security-standard-v3": (
            "All laptops must use full disk encryption. "
            "Privileged access requires MFA and quarterly review."
        ),
    }

    all_chunks: List[Chunk] = []
    for doc_id, content in docs.items():
        all_chunks.extend(chunk_text(doc_id, content))

    index = build_index(all_chunks)

    question = "When do I need manager approval for expenses?"
    retrieved = retrieve(question, index, top_k=3)
    context = assemble_context(retrieved)

    system_prompt = (
        "You are an enterprise support assistant. Use only the retrieved context. "
        "If evidence is missing, say so clearly."
    )
    final_prompt = build_prompt(system_prompt, question, context)

    print("=== Final Prompt Sent To LLM ===")
    print(final_prompt)


if __name__ == "__main__":
    demo()
