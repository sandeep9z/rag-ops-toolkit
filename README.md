# RAG Ops Toolkit

Production-grade Retrieval-Augmented Generation (RAG) pipeline with FastAPI serving, LangChain orchestration, Pinecone/Chroma vector store, and full CI/CD via GitHub Actions.

## Architecture

```
Documents ──▶ Ingestion Pipeline ──▶ Chunking + Embedding ──▶ Vector Store (Pinecone/Chroma)
                                                                        │
User Query ──▶ FastAPI /query ──▶ Embed query ──────────────▶ Similarity Search
                                                                        │
                                                              Top-K Chunks + Context
                                                                        │
                                                              LLM (Claude / GPT-4o)
                                                                        │
                                                              Grounded Response ◀──
```

## Features

- FastAPI serving with `/ingest` and `/query` endpoints
- LangChain orchestration with pluggable LLM backends (Claude, OpenAI)
- Pinecone or Chroma vector store (configurable)
- Chunking strategies: recursive character, semantic, token-based
- Metadata filtering for namespace-scoped retrieval
- OpenTelemetry tracing for retrieval latency and chunk hit rate
- Docker Compose for local development
- GitHub Actions CI with unit tests, Trivy scan, and Docker image push

## Quick Start

```bash
# Copy env vars
cp .env.example .env
# Fill in ANTHROPIC_API_KEY or OPENAI_API_KEY and PINECONE_API_KEY

# Run locally
docker compose up

# Ingest documents
curl -X POST http://localhost:8080/ingest \
  -H "Content-Type: application/json" \
  -d '{"source": "s3://my-bucket/docs/", "namespace": "platform-runbooks"}'

# Query
curl -X POST http://localhost:8080/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How do I drain a Kubernetes node?", "namespace": "platform-runbooks", "top_k": 5}'
```

## Configuration

| Variable | Description |
|----------|-------------|
| `VECTOR_STORE` | `pinecone` or `chroma` |
| `LLM_PROVIDER` | `anthropic` or `openai` |
| `ANTHROPIC_API_KEY` | Claude API key |
| `CHUNK_SIZE` | Characters per chunk (default 1000) |
| `CHUNK_OVERLAP` | Overlap between chunks (default 200) |

## Directory Structure

```
app/            FastAPI application (routes, models, config)
pipeline/       Ingestion pipeline (loader, chunker, embedder)
vectorstore/    Vector store abstraction (Pinecone + Chroma adapters)
docker/         Dockerfile and docker-compose
.github/        CI/CD workflows
```
