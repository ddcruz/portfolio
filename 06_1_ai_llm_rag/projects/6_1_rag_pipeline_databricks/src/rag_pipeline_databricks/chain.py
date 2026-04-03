from __future__ import annotations

from typing import Any

from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI


RAG_PROMPT = PromptTemplate.from_template(
    """
You are a reliable assistant. Use only the provided context.
If the answer is not in the context, reply with: I do not know based on the provided documents.

Context:
{context}

Question:
{question}
""".strip()
)


def ask_rag(
    vector_store: Any,
    question: str,
    chat_model: str,
    top_k: int,
) -> dict[str, Any]:
    retriever = vector_store.as_retriever(search_kwargs={"k": top_k})
    docs = retriever.invoke(question)
    context = "\n\n".join(d.page_content for d in docs)

    llm = ChatOpenAI(model=chat_model, temperature=0)
    prompt = RAG_PROMPT.format(context=context, question=question)
    response = llm.invoke(prompt)

    return {
        "question": question,
        "answer": response.content,
        "retrieved_docs": docs,
    }
