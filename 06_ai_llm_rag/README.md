# 06 AI LLM RAG

## Purpose
AI engineering patterns with LLM workflows and retrieval-augmented generation.

## Pattern Implemented
Support assistant RAG workflow for answering policy and process questions using grounded enterprise documents.

## Architecture
1. Ingest source documents (PDF, Markdown, HTML, tickets).
2. Chunk text with overlap and attach metadata (source, title, section, timestamp).
3. Generate embeddings and index vectors in a retrieval store.
4. Retrieve top-k chunks for each user query.
5. Re-rank and assemble context window.
6. Build final prompt with system rules + retrieved evidence.
7. Generate answer with citations and confidence note.
8. Log request, retrieval diagnostics, output quality, and token cost.

```mermaid
flowchart TD
	A[Raw Documents] --> B[Chunk + Metadata]
	B --> C[Embeddings]
	C --> D[Vector Index]
	E[User Query] --> F[Query Embedding]
	F --> D
	D --> G[Top-k Retrieval]
	G --> H[Prompt Assembly]
	H --> I[LLM Generation]
	I --> J[Answer + Citations]
	J --> K[Evaluation + Monitoring]
```

## Build Steps
1. Define use case and success metrics.
2. Create document ingestion and chunking strategy.
3. Pick embedding model and vector store.
4. Implement retrieval and optional re-ranking.
5. Write system prompt with grounding and refusal policy.
6. Add evaluation set with expected answers and citation checks.
7. Track latency, quality, and cost.
8. Iterate on chunk size, top-k, and prompt instructions.

## What To Include
- Prompt and context strategy
- Embedding and retrieval pipeline
- Evaluation and guardrails
- Cost and performance tradeoffs

## Artifacts
- [x] Sample prompts: `prompts/system_prompt.md`, `prompts/user_prompt_template.md`
- [x] Retrieval pipeline code: `pipeline/rag_pipeline.py`
- [x] Evaluation results: `evaluation/evaluation.md`
- [x] FAISS + OpenAI RAG pipeline: `pipeline/faiss_openai_rag.py`
- [x] Automated evaluator script: `evaluation/evaluate_rag_csv.py`
- [x] Test CSV: `evaluation/sample_eval.csv`
- [x] Sample source docs: `docs/policy-handbook-2026.md`, `docs/security-standard-v3.md`

## Real Vector DB + LLM Integration
This module now includes a real vector database implementation using FAISS and LLM calls via OpenAI.

### Setup
1. Install dependencies:
	 - `pip install -r requirements.txt`
2. Set environment variables (or copy `.env.example` values into your environment):
	 - `OPENAI_API_KEY`
	 - `OPENAI_EMBEDDING_MODEL` (optional)
	 - `OPENAI_CHAT_MODEL` (optional)

### Run One RAG Query
```bash
# Option 1: Using local embeddings (no OpenAI quota needed, for testing)
python pipeline/faiss_openai_rag.py \
	--docs docs \
	--query "What is required for privileged access?" \
	--top-k 5 \
	--use-local

# Option 2: Using OpenAI API (requires valid OPENAI_API_KEY and billing)
python pipeline/faiss_openai_rag.py \
	--docs docs \
	--query "When do expense approvals require manager sign-off?" \
	--top-k 5
```

### Run Automated Evaluator From CSV
```bash
# Option 1: Using local embeddings (no OpenAI quota needed, for testing)
python evaluation/evaluate_rag_csv.py \
	--docs docs \
	--csv evaluation/sample_eval.csv \
	--top-k 5 \
	--use-local

# Option 2: Using OpenAI API (requires valid OPENAI_API_KEY and billing)
python evaluation/evaluate_rag_csv.py \
	--docs docs \
	--csv evaluation/sample_eval.csv \
	--top-k 5
```

Evaluator outputs:
- Groundedness (token overlap proxy between answer and retrieved context)
- Citation precision (citations that match retrieved chunks)
- Citation recall (citations that match expected sources from CSV)

## Troubleshooting

### OpenAI API Quota Error
If you see `insufficient_quota` error:
1. Check your OpenAI account at https://platform.openai.com/account/billing/overview
2. Ensure you have a valid payment method set (free trial credits may have expired)
3. Check your usage and plan at https://platform.openai.com/account/billing/limits
4. **Temporary fix**: Use `--use-local` flag to test with local embeddings (no API calls needed)

## Prompt And Context Strategy
- Keep a strict system instruction that disallows unsupported claims.
- Include only top-ranked chunks to reduce context noise.
- Require source citations in each answer.
- Return "insufficient evidence" when retrieval confidence is low.

## Evaluation And Guardrails
- Quality metrics: groundedness, correctness, relevance.
- Safety metrics: policy compliance, refusal quality.
- Retrieval metrics: recall@k, MRR, context precision.
- Operational metrics: p95 latency, input/output tokens, cost per request.

## Cost And Performance Tradeoffs
- Larger chunks improve semantic continuity but can reduce precision.
- Higher top-k improves recall but increases token cost.
- Re-ranking improves quality at added latency.
- Caching frequent queries reduces both latency and cost.

## Status
- [x] Draft
- [ ] In review
- [ ] Finalized

## Next Steps
1. Run pipeline on a real document set (100-1000 files).
2. Evaluate with at least 25 benchmark questions.
3. Add one experiment table comparing chunk/top-k settings.
4. Finalize with screenshots of retrieval traces and KPI summary.
