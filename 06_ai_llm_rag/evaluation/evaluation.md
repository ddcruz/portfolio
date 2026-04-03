# Evaluation Plan And Results

## Dataset
- Domain: Internal support and policy Q&A
- Total benchmark questions: 25 (recommended minimum)
- Question mix:
  - 10 factual lookup
  - 8 procedural
  - 4 ambiguous/multi-hop
  - 3 unanswerable (should refuse)

## Metrics
- Groundedness: % of claims supported by cited context
- Correctness: % matching expected answer rubric
- Retrieval Recall@5: Relevant chunk appears in top 5
- Citation Accuracy: Correct source attached to claims
- Refusal Quality: Correctly declines unanswerable questions
- p95 Latency (ms)
- Cost per 100 requests

## Baseline Result Template
| Metric | Baseline | Target |
|---|---:|---:|
| Groundedness | TBD | >= 0.90 |
| Correctness | TBD | >= 0.85 |
| Recall@5 | TBD | >= 0.92 |
| Citation Accuracy | TBD | >= 0.95 |
| Refusal Quality | TBD | >= 0.95 |
| p95 Latency | TBD | <= 2500 ms |
| Cost / 100 req | TBD | <= $3.00 |

## Guardrails
- Block unsupported claims.
- Force explicit uncertainty language for low-evidence responses.
- Log prompt, retrieved chunks, answer, citations, latency, and token usage.

## Experiment Table
| Experiment | Chunk Size | Overlap | Top-k | Re-ranker | Groundedness | Correctness | Cost |
|---|---:|---:|---:|---|---:|---:|---:|
| E1 | 500 | 50 | 4 | No | TBD | TBD | TBD |
| E2 | 700 | 100 | 5 | Yes | TBD | TBD | TBD |
