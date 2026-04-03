from __future__ import annotations

from typing import Any


def keyword_match_score(answer: str, expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 0.0

    answer_lower = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
    return hits / len(expected_keywords)


def evaluate_response(result: dict[str, Any], expected_keywords: list[str]) -> dict[str, Any]:
    score = keyword_match_score(result["answer"], expected_keywords)
    return {
        "question": result["question"],
        "score": score,
        "expected_keywords": expected_keywords,
    }
