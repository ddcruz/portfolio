"""Automated evaluator for RAG outputs from a test CSV.

CSV columns:
- question (required)
- expected_sources (optional, semicolon-separated source IDs)

Example:
question,expected_sources
"When is manager approval required?","policy.md#chunk-0;policy.md#chunk-1"
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import re
from dataclasses import dataclass
from statistics import mean
from typing import Dict, List, Sequence, Set

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from pipeline.faiss_openai_rag import DEFAULT_CHAT_MODEL, DEFAULT_EMBEDDING_MODEL, FaissOpenAIRAG


CITATION_REGEX = re.compile(r"\[source:([^\]]+)\]")
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "with",
}


@dataclass
class RowScore:
    question: str
    groundedness: float
    citation_precision: float
    citation_recall: float


def parse_sources(raw: str) -> Set[str]:
    if not raw:
        return set()
    return {token.strip() for token in raw.split(";") if token.strip()}


def extract_citations(answer: str) -> Set[str]:
    return {match.strip() for match in CITATION_REGEX.findall(answer)}


def tokenize(text: str) -> List[str]:
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower())
    tokens = [token for token in cleaned.split() if token and token not in STOPWORDS]
    return tokens


def groundedness_score(answer: str, retrieved_context: str) -> float:
    answer_tokens = set(tokenize(answer))
    if not answer_tokens:
        return 0.0

    context_tokens = set(tokenize(retrieved_context))
    supported = len(answer_tokens.intersection(context_tokens))
    return supported / len(answer_tokens)


def precision(predicted: Set[str], valid: Set[str]) -> float:
    if not predicted:
        return 0.0
    return len(predicted.intersection(valid)) / len(predicted)


def recall(predicted: Set[str], expected: Set[str]) -> float:
    if not expected:
        return 1.0
    return len(predicted.intersection(expected)) / len(expected)


def evaluate(
    rag: FaissOpenAIRAG,
    rows: Sequence[Dict[str, str]],
    top_k: int,
) -> List[RowScore]:
    scores: List[RowScore] = []

    for row in rows:
        question = row.get("question", "").strip()
        if not question:
            continue

        expected = parse_sources(row.get("expected_sources", ""))
        result = rag.answer(question, top_k=top_k)

        answer = str(result["answer"])
        context = str(result["context"])
        retrieved_sources = {
            str(item["source_id"]) for item in result["retrieved"] if "source_id" in item
        }
        predicted_citations = extract_citations(answer)

        scores.append(
            RowScore(
                question=question,
                groundedness=groundedness_score(answer, context),
                citation_precision=precision(predicted_citations, retrieved_sources),
                citation_recall=recall(predicted_citations, expected),
            )
        )

    return scores


def load_csv(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        return list(reader)


def print_summary(scores: Sequence[RowScore]) -> None:
    if not scores:
        print("No valid rows found in CSV.")
        return

    avg_groundedness = mean(item.groundedness for item in scores)
    avg_precision = mean(item.citation_precision for item in scores)
    avg_recall = mean(item.citation_recall for item in scores)

    print("=== Evaluation Summary ===")
    print(f"Rows evaluated: {len(scores)}")
    print(f"Groundedness: {avg_groundedness:.3f}")
    print(f"Citation Precision: {avg_precision:.3f}")
    print(f"Citation Recall: {avg_recall:.3f}")

    print("\n=== Per Question ===")
    for item in scores:
        print(
            f"- {item.question} | groundedness={item.groundedness:.3f} "
            f"| citation_precision={item.citation_precision:.3f} "
            f"| citation_recall={item.citation_recall:.3f}"
        )


def run_cli() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG with question CSV.")
    parser.add_argument("--docs", required=True, help="Path to docs folder")
    parser.add_argument("--csv", required=True, help="Path to evaluation CSV")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--chat-model", default=None)
    parser.add_argument(
        "--use-local",
        action="store_true",
        help="Use local embeddings/generation (no OpenAI quota needed)",
    )
    args = parser.parse_args()

    rag = FaissOpenAIRAG(
        docs_path=args.docs,
        embedding_model=args.embedding_model or DEFAULT_EMBEDDING_MODEL,
        chat_model=args.chat_model or DEFAULT_CHAT_MODEL,
        use_local=args.use_local,
    )
    rag.build()

    rows = load_csv(args.csv)
    scores = evaluate(rag, rows, top_k=args.top_k)
    print_summary(scores)


if __name__ == "__main__":
    run_cli()
