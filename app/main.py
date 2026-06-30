"""RAG Ops Toolkit - FastAPI application."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager
import logging

from pipeline.ingestion import ingest_documents
from pipeline.retrieval import retrieve_and_generate

logger = logging.getLogger(__name__)


class IngestRequest(BaseModel):
    source: str
    namespace: str = "default"
    chunk_size: int = 1000
    chunk_overlap: int = 200


class QueryRequest(BaseModel):
    query: str
    namespace: str = "default"
    top_k: int = 5
    llm_provider: str = "anthropic"


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    retrieval_latency_ms: float
    chunks_used: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("RAG Ops Toolkit starting up")
    yield
    logger.info("RAG Ops Toolkit shutting down")


app = FastAPI(
    title="RAG Ops Toolkit",
    description="Production RAG pipeline with LangChain and pluggable vector stores",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/ingest")
async def ingest(request: IngestRequest):
    try:
        result = await ingest_documents(
            source=request.source,
            namespace=request.namespace,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
        )
        return {"status": "success", "chunks_ingested": result["chunks_ingested"]}
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    try:
        result = await retrieve_and_generate(
            query=request.query,
            namespace=request.namespace,
            top_k=request.top_k,
            llm_provider=request.llm_provider,
        )
        return QueryResponse(**result)
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
