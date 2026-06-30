"""Document ingestion pipeline: load -> chunk -> embed -> upsert."""

import time
import logging
from typing import Any
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import S3DirectoryLoader, DirectoryLoader

from vectorstore.client import get_vector_store

logger = logging.getLogger(__name__)


async def ingest_documents(
    source: str,
    namespace: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> dict[str, Any]:
    start = time.time()

    # Load documents
    if source.startswith("s3://"):
        bucket, prefix = source[5:].split("/", 1)
        loader = S3DirectoryLoader(bucket, prefix=prefix)
    else:
        loader = DirectoryLoader(source)

    documents = loader.load()
    logger.info(f"Loaded {len(documents)} documents from {source}")

    # Chunk
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    logger.info(f"Split into {len(chunks)} chunks")

    # Embed and upsert
    vs = get_vector_store(namespace=namespace)
    vs.add_documents(chunks)

    elapsed = time.time() - start
    logger.info(f"Ingestion complete: {len(chunks)} chunks in {elapsed:.2f}s")

    return {
        "chunks_ingested": len(chunks),
        "source": source,
        "namespace": namespace,
        "elapsed_seconds": elapsed,
    }
