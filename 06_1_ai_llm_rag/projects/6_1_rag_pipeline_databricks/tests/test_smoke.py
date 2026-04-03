from rag_pipeline_databricks.evaluate import keyword_match_score
from rag_pipeline_databricks.ingest import chunk_documents


def test_chunk_documents_creates_chunks() -> None:
    docs = [{"doc_id": "doc1", "source": "test", "text": "hello world " * 50}]
    chunks = chunk_documents(docs, chunk_size=100, chunk_overlap=10)

    assert len(chunks) > 1
    assert chunks[0]["doc_id"] == "doc1"


def test_keyword_match_score() -> None:
    score = keyword_match_score("Return policy is 30 days", ["policy", "days"])
    assert score == 1.0
