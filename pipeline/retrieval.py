"""Retrieval and generation pipeline."""

import time
import logging
import os
from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

from vectorstore.client import get_vector_store

logger = logging.getLogger(__name__)

RAG_PROMPT = PromptTemplate(
    template="""You are a helpful assistant. Use the following context to answer the question.
If the context does not contain enough information, say so clearly.

Context:
{context}

Question: {question}

Answer:""",
    input_variables=["context", "question"],
)


def get_llm(provider: str):
    if provider == "anthropic":
        return ChatAnthropic(
            model="claude-sonnet-4-6",
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
        )
    elif provider == "openai":
        return ChatOpenAI(
            model="gpt-4o",
            openai_api_key=os.getenv("OPENAI_API_KEY"),
        )
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")


async def retrieve_and_generate(
    query: str,
    namespace: str,
    top_k: int = 5,
    llm_provider: str = "anthropic",
) -> dict[str, Any]:
    start = time.time()

    vs = get_vector_store(namespace=namespace)
    retriever = vs.as_retriever(search_kwargs={"k": top_k})

    llm = get_llm(llm_provider)
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": RAG_PROMPT},
        return_source_documents=True,
    )

    result = chain.invoke({"query": query})
    elapsed_ms = (time.time() - start) * 1000

    sources = [
        {
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page", 0),
        }
        for doc in result.get("source_documents", [])
    ]

    return {
        "answer": result["result"],
        "sources": sources,
        "retrieval_latency_ms": elapsed_ms,
        "chunks_used": len(sources),
    }
