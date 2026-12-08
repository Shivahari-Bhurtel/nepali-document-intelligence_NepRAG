"""Reusable end-to-end document ingestion and question-answering workflows."""

from __future__ import annotations

import logging
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import uuid
from typing import Any

from qdrant_client import QdrantClient

from neprag.chunking import chunk_documents
from neprag.context_builder import ContextReference, build_context
from neprag.embedding import (
    EmbeddingConfig,
    embed_chunks,
    load_embedding_model,
)
from neprag.generation import GenerationConfig, generate_answer
from neprag.pdf_loader import load_pdf
from neprag.performance import log_performance
from neprag.qdrant_store import (
    QdrantConfig,
    document_identity,
    insert_embedded_chunks,
    open_qdrant,
)
from neprag.retrieval import RetrievalResult, semantic_search
from neprag.text_preprocessing import preprocess_documents


logger = logging.getLogger(__name__)


def _ollama_performance_fields(response_metadata: dict[str, Any]) -> dict[str, Any]:
    usage_metadata = response_metadata.get("usage_metadata")
    if not isinstance(usage_metadata, dict):
        usage_metadata = {}

    fields: dict[str, Any] = {}
    for metadata_key, log_key in (
        ("load_duration", "ollama_model_load_seconds"),
        ("prompt_eval_duration", "ollama_prompt_eval_seconds"),
        ("eval_duration", "ollama_generation_eval_seconds"),
    ):
        value = response_metadata.get(metadata_key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            fields[log_key] = value / 1_000_000_000
            if metadata_key == "load_duration":
                fields["model_load_state"] = "cold" if value > 0 else "warm"

    for metadata_key, usage_key, log_key in (
        ("prompt_eval_count", "input_tokens", "ollama_prompt_tokens"),
        ("eval_count", "output_tokens", "ollama_generated_tokens"),
    ):
        value = response_metadata.get(metadata_key, usage_metadata.get(usage_key))
        if isinstance(value, int) and not isinstance(value, bool):
            fields[log_key] = value
    return fields


@dataclass(frozen=True)
class IngestionResult:
    """Summary of a PDF ingestion and Qdrant upsert."""

    source: str
    filename: str
    page_count: int
    empty_page_count: int
    chunk_count: int
    upserted_point_count: int
    extraction_method_counts: dict[str, int]


@dataclass(frozen=True)
class QuestionAnswerResult:
    """Generated answer plus the evidence and retrieval details behind it."""

    question: str
    answer: str
    citations_used: tuple[ContextReference, ...]
    source_references: tuple[ContextReference, ...]
    retrieved_results: tuple[RetrievalResult, ...]
    retrieval_metadata: dict[str, Any]
    model_name: str
    response_metadata: dict[str, Any]


def ingest_pdf(
    pdf_path: str | Path,
    *,
    embedding_model: Any | None = None,
    qdrant_client: QdrantClient | None = None,
    embedding_config: EmbeddingConfig | None = None,
    qdrant_config: QdrantConfig | None = None,
    ocr_language: str = "nep+eng",
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> IngestionResult:
    """Load, preprocess, chunk, embed, and upsert one PDF.

    Existing points are never deleted. The storage layer assigns deterministic
    point IDs, so ingesting the same PDF again replaces its points in place;
    different PDF content receives a different document identity.
    """
    ingestion_started = perf_counter()
    timings = {"ocr_seconds": 0.0}

    def record_loader_timing(stage: str, duration: float) -> None:
        if stage == "ocr_seconds":
            timings[stage] += duration

    path = Path(pdf_path).expanduser()
    source = str(path.resolve())
    extraction_started = perf_counter()
    pages = load_pdf(
        path,
        ocr_language=ocr_language,
        timing_callback=record_loader_timing,
    )
    timings["pdf_extraction_seconds"] = perf_counter() - extraction_started

    preprocessing_started = perf_counter()
    processed_pages = preprocess_documents(pages)
    timings["text_preprocessing_seconds"] = perf_counter() - preprocessing_started

    chunking_started = perf_counter()
    chunks = chunk_documents(
        processed_pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    timings["chunking_seconds"] = perf_counter() - chunking_started
    extraction_methods = Counter(
        str(page.metadata.get("extraction_method", "unknown")) for page in pages
    )

    if not chunks:
        timings.update(
            embedding_generation_seconds=0.0,
            qdrant_client_open_seconds=0.0,
            qdrant_insertion_seconds=0.0,
            total_ingestion_seconds=perf_counter() - ingestion_started,
        )
        log_performance(
            logger,
            "ingestion_complete",
            document_id=None,
            filename=path.name,
            chunk_count=0,
            upserted_point_count=0,
            **timings,
        )
        return IngestionResult(
            source=source,
            filename=path.name,
            page_count=len(pages),
            empty_page_count=sum(not page.page_content.strip() for page in pages),
            chunk_count=0,
            upserted_point_count=0,
            extraction_method_counts=dict(extraction_methods),
        )

    identity_started = perf_counter()
    document_id = document_identity(path)
    timings["document_identity_seconds"] = perf_counter() - identity_started

    embed_settings = embedding_config or EmbeddingConfig()
    model = (
        embedding_model
        if embedding_model is not None
        else load_embedding_model(embed_settings)
    )
    embedding_started = perf_counter()
    vectors = embed_chunks(chunks, model, batch_size=embed_settings.batch_size)
    timings["embedding_generation_seconds"] = perf_counter() - embedding_started

    owns_client = qdrant_client is None
    client = qdrant_client
    try:
        if client is None:
            qdrant_open_started = perf_counter()
            client = open_qdrant(qdrant_config)
            timings["qdrant_client_open_seconds"] = perf_counter() - qdrant_open_started
        else:
            timings["qdrant_client_open_seconds"] = 0.0
        insertion_started = perf_counter()
        point_ids = insert_embedded_chunks(
            client,
            chunks,
            vectors,
            path,
            config=qdrant_config,
            document_id=document_id,
        )
        timings["qdrant_insertion_seconds"] = perf_counter() - insertion_started
    finally:
        if owns_client and client is not None:
            client.close()

    timings["total_ingestion_seconds"] = perf_counter() - ingestion_started
    log_performance(
        logger,
        "ingestion_complete",
        document_id=document_id,
        filename=path.name,
        chunk_count=len(chunks),
        upserted_point_count=len(point_ids),
        **timings,
    )
    return IngestionResult(
        source=source,
        filename=path.name,
        page_count=len(pages),
        empty_page_count=sum(not page.page_content.strip() for page in pages),
        chunk_count=len(chunks),
        upserted_point_count=len(point_ids),
        extraction_method_counts=dict(extraction_methods),
    )


def answer_question(
    question: str,
    *,
    embedding_model: Any | None = None,
    qdrant_client: QdrantClient | None = None,
    embedding_config: EmbeddingConfig | None = None,
    qdrant_config: QdrantConfig | None = None,
    generation_config: GenerationConfig | None = None,
    top_k: int = 5,
    source: str | None = None,
    max_context_chars: int = 12_000,
    duplicate_similarity_threshold: float = 0.90,
    request_id: str | None = None,
) -> QuestionAnswerResult:
    """Retrieve evidence, build citation-aware context, and generate an answer."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must contain non-whitespace text")

    request_id = request_id or uuid.uuid4().hex
    answer_started = perf_counter()
    timings: dict[str, float] = {}
    embed_settings = embedding_config or EmbeddingConfig()
    model = (
        embedding_model
        if embedding_model is not None
        else load_embedding_model(embed_settings)
    )
    owns_client = qdrant_client is None
    client = qdrant_client
    try:
        if client is None:
            client = open_qdrant(qdrant_config)
        retrieved = semantic_search(
            question,
            client,
            model,
            top_k=top_k,
            source=source,
            config=qdrant_config,
            timings=timings,
        )
        context_started = perf_counter()
        context = build_context(
            retrieved,
            max_chars=max_context_chars,
            duplicate_similarity_threshold=duplicate_similarity_threshold,
        )
        timings["context_construction_seconds"] = perf_counter() - context_started
        generation_started = perf_counter()
        generated = generate_answer(
            question,
            context,
            config=generation_config,
        )
        timings["llm_generation_seconds"] = perf_counter() - generation_started
    finally:
        if owns_client and client is not None:
            client.close()

    timings["pipeline_question_answering_seconds"] = perf_counter() - answer_started
    response_metadata = generated.response_metadata
    ollama_fields = _ollama_performance_fields(response_metadata)

    retrieved_document_count = len(
        {result.source for result in retrieved if result.source is not None}
    )
    log_performance(
        logger,
        "question_answering_pipeline",
        request_id=request_id,
        model_name=generated.model_name,
        retrieved_document_count=retrieved_document_count,
        retrieved_chunk_count=len(retrieved),
        context_document_count=len(
            {reference.source for reference in context.sources if reference.source is not None}
        ),
        **timings,
        **ollama_fields,
    )

    return QuestionAnswerResult(
        question=question,
        answer=generated.answer,
        citations_used=generated.citations_used,
        source_references=context.sources,
        retrieved_results=tuple(retrieved),
        retrieval_metadata={
            "top_k": top_k,
            "source_filter": source,
            "retrieved_count": len(retrieved),
            "context_reference_count": len(context.sources),
            "context_character_count": context.character_count,
            "skipped_duplicates": context.skipped_duplicates,
            "skipped_over_limit": context.skipped_over_limit,
            "scores": [result.score for result in retrieved],
        },
        model_name=generated.model_name,
        response_metadata=response_metadata,
    )
