"""Dense semantic search over NepRAG's local Qdrant collection."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient, models

from neprag.qdrant_store import QdrantConfig


@dataclass(frozen=True)
class RetrievalResult:
    """A retrieved chunk, its original metadata, and cosine similarity score."""

    page_content: str
    source: str | None
    page: int | None
    printed_page: str | None
    chunk_index: int | None
    extraction_method: str | None
    extraction_quality: str | None
    review_required: bool | None
    quality_flags: list[str]
    score: float
    metadata: dict[str, Any]
    point_id: str


def semantic_search(
    query: str,
    client: QdrantClient,
    embedding_model: Embeddings,
    *,
    top_k: int = 5,
    source: str | None = None,
    config: QdrantConfig | None = None,
    timings: dict[str, float] | None = None,
) -> list[RetrievalResult]:
    """Embed a Nepali or English query and return its closest stored chunks.

    ``source`` matches the exact ``metadata.source`` value saved during PDF
    ingestion (normally the absolute path). BGE-M3 uses the same dense query
    embedding interface as document embeddings and needs no query prefix.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must contain non-whitespace text")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if source is not None and not source.strip():
        raise ValueError("source filter must not be empty")

    settings = config or QdrantConfig()
    embedding_started = perf_counter()
    try:
        vector = embedding_model.embed_query(query.strip())
    finally:
        if timings is not None:
            timings["query_embedding_seconds"] = perf_counter() - embedding_started
    if len(vector) != settings.vector_size:
        raise ValueError(
            f"Query embedding has {len(vector)} dimensions; expected {settings.vector_size}"
        )
    if any(not math.isfinite(value) for value in vector):
        raise ValueError("Query embedding must contain only finite values")

    query_filter = None
    if source is not None:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.source", match=models.MatchValue(value=source)
                )
            ]
        )

    retrieval_started = perf_counter()
    try:
        response = client.query_points(
            collection_name=settings.collection_name,
            query=list(vector),
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )
    finally:
        if timings is not None:
            timings["qdrant_retrieval_seconds"] = perf_counter() - retrieval_started
    results: list[RetrievalResult] = []
    for point in response.points:
        payload = point.payload or {}
        metadata = deepcopy(payload.get("metadata") or {})
        results.append(
            RetrievalResult(
                page_content=str(payload.get("page_content", "")),
                source=metadata.get("source"),
                page=metadata.get("page"),
                printed_page=metadata.get("printed_page"),
                chunk_index=metadata.get("chunk_index"),
                extraction_method=metadata.get("extraction_method"),
                extraction_quality=metadata.get("extraction_quality"),
                review_required=metadata.get("review_required"),
                quality_flags=deepcopy(metadata.get("quality_flags") or []),
                score=float(point.score),
                metadata=metadata,
                point_id=str(point.id),
            )
        )
    return results
