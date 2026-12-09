"""Reusable end-to-end document ingestion and question-answering workflows."""

from __future__ import annotations

import logging
import hashlib
import json
import math
import os
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import uuid
from typing import Any

from qdrant_client import QdrantClient
from langchain_core.documents import Document

from neprag.chunking import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    chunk_documents,
)
from neprag.context_builder import ContextReference, build_context
from neprag.embedding import (
    EmbeddingConfig,
    embed_chunks,
    get_embedding_tokenizer,
    load_embedding_model,
)
from neprag.generation import GenerationConfig, generate_answer
from neprag.ingestion_cache import IngestionCache
from neprag.ocr_corrections import (
    apply_document_corrections,
    apply_retrieval_corrections,
    load_ocr_corrections,
)
from neprag.pdf_loader import OCR_PAGE_SEGMENTATION_MODE, OCR_RENDER_DPI, load_pdf
from neprag.performance import log_performance
from neprag.qdrant_store import (
    QdrantConfig,
    chunk_point_ids,
    document_identity,
    existing_chunk_vectors,
    insert_embedded_chunks,
    open_qdrant,
    point_ids_exist,
    remove_stale_document_points,
    verify_indexed_chunks,
)
from neprag.retrieval import RetrievalResult, rerank_by_lexical_overlap, semantic_search
from neprag.text_preprocessing import preprocess_documents


logger = logging.getLogger(__name__)
PDF_EXTRACTION_CACHE_VERSION = 1
TEXT_PREPROCESSING_CACHE_VERSION = 1
CHUNKING_CACHE_VERSION = 1
EMBEDDING_CACHE_VERSION = 1


def _resolve_qdrant_config(
    embedding_config: EmbeddingConfig,
    qdrant_config: QdrantConfig | None,
) -> QdrantConfig:
    settings = qdrant_config or QdrantConfig.from_env()
    if settings.embedding_model != embedding_config.model_name:
        raise ValueError(
            "Qdrant collection embedding model does not match the configured embedding model"
        )
    if settings.vector_size != embedding_config.vector_size:
        raise ValueError(
            f"Qdrant collection has {settings.vector_size} dimensions but "
            f"{embedding_config.model_name} produces {embedding_config.vector_size}"
        )
    return settings


def _local_generation_performance_fields(response_metadata: dict[str, Any]) -> dict[str, Any]:
    usage_metadata = response_metadata.get("usage_metadata")
    if not isinstance(usage_metadata, dict):
        usage_metadata = {}

    fields: dict[str, Any] = {}
    llama_timings = response_metadata.get("timings")
    if not isinstance(llama_timings, dict):
        llama_timings = {}
    for usage_key, timing_key, log_key in (
        ("input_tokens", "prompt_n", "llama_cpp_prompt_tokens"),
        ("output_tokens", "predicted_n", "llama_cpp_generated_tokens"),
    ):
        value = llama_timings.get(timing_key, usage_metadata.get(usage_key))
        if isinstance(value, int) and not isinstance(value, bool):
            fields[log_key] = value
    for timing_key, log_key in (
        ("prompt_ms", "llama_cpp_prompt_eval_seconds"),
        ("predicted_ms", "llama_cpp_generation_eval_seconds"),
    ):
        value = llama_timings.get(timing_key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            fields[log_key] = value / 1000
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
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ingestion_cache: IngestionCache | None = None,
    remove_stale_points: bool = True,
) -> IngestionResult:
    """Load, preprocess, chunk, embed, and upsert one PDF.

    Existing points are never deleted. The storage layer assigns deterministic
    point IDs, so ingesting the same PDF again replaces its points in place;
    different PDF content receives a different document identity.
    """
    ingestion_started = perf_counter()
    timings: dict[str, float] = {
        "pdf_fingerprint_seconds": 0.0,
        "pdf_open_seconds": 0.0,
        "page_inspection_seconds": 0.0,
        "native_text_extraction_seconds": 0.0,
        "native_text_quality_seconds": 0.0,
        "native_text_profile_seconds": 0.0,
        "ocr_render_seconds": 0.0,
        "tesseract_ocr_seconds": 0.0,
        "folio_detection_seconds": 0.0,
        "folio_confirmation_render_seconds": 0.0,
        "folio_confirmation_tesseract_seconds": 0.0,
        "ocr_seconds": 0.0,
        "page_document_build_seconds": 0.0,
        "text_preprocessing_seconds": 0.0,
        "tokenization_seconds": 0.0,
        "tokenization_calls": 0.0,
        "chunking_seconds": 0.0,
        "embedding_model_load_seconds": 0.0,
        "embedding_generation_seconds": 0.0,
        "embedding_reuse_seconds": 0.0,
        "qdrant_client_open_seconds": 0.0,
        "qdrant_index_check_seconds": 0.0,
        "qdrant_insertion_seconds": 0.0,
        "ingestion_cache_read_seconds": 0.0,
        "ingestion_cache_write_seconds": 0.0,
    }
    embed_settings = embedding_config or EmbeddingConfig.from_env()
    store_settings = _resolve_qdrant_config(embed_settings, qdrant_config)
    cache = ingestion_cache or IngestionCache.from_env()
    ocr_corrections = load_ocr_corrections()
    correction_fingerprint = hashlib.sha256(
        json.dumps(
            [correction.__dict__ for correction in ocr_corrections],
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    def record_stage_timing(stage: str, duration: float) -> None:
        timings[stage] = timings.get(stage, 0.0) + duration

    path = Path(pdf_path).expanduser()
    source = str(path.resolve())
    fingerprint_started = perf_counter()
    document_id = document_identity(path)
    timings["pdf_fingerprint_seconds"] = perf_counter() - fingerprint_started

    extracted_pages_key = cache.make_key(
        "extracted_pages",
        {
            "document_sha256": document_id,
            "ocr_language": ocr_language,
            "ocr_render_dpi": OCR_RENDER_DPI,
            "ocr_page_segmentation_mode": OCR_PAGE_SEGMENTATION_MODE,
            "pdf_extraction_version": PDF_EXTRACTION_CACHE_VERSION,
        },
    )
    processed_pages_key = cache.make_key(
        "preprocessed_pages",
        {
            "extracted_pages_key": extracted_pages_key,
            "preprocessing_version": TEXT_PREPROCESSING_CACHE_VERSION,
            "ocr_correction_fingerprint": correction_fingerprint,
        },
    )
    chunk_cache_key = cache.make_key(
        "chunks",
        {
            "processed_pages_key": processed_pages_key,
            "source_filename": path.name,
            "embedding_model": embed_settings.model_name,
            "embedding_dimension": embed_settings.vector_size,
            "embedding_cache_version": EMBEDDING_CACHE_VERSION,
            "normalize_embeddings": embed_settings.normalize_embeddings,
            "max_sequence_length": embed_settings.max_sequence_length,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "chunking_version": CHUNKING_CACHE_VERSION,
        },
    )
    indexed_state_key = cache.make_key(
        "indexed_document",
        {
            "chunk_cache_key": chunk_cache_key,
            "document_sha256": document_id,
            "qdrant_storage_path": str(store_settings.storage_path.expanduser().resolve()),
            "qdrant_collection": store_settings.collection_name,
            "qdrant_vector_size": store_settings.vector_size,
            "embedding_model": embed_settings.model_name,
            "embedding_dimension": embed_settings.vector_size,
            "normalize_embeddings": embed_settings.normalize_embeddings,
            "embedding_cache_version": EMBEDDING_CACHE_VERSION,
            "source_filename": path.name,
        },
    )

    def cache_get_documents(key: str) -> list[Document] | None:
        started = perf_counter()
        documents = cache.get_documents(key)
        timings["ingestion_cache_read_seconds"] += perf_counter() - started
        return documents

    def cache_put_documents(key: str, documents: list[Document]) -> None:
        started = perf_counter()
        cache.put_documents(key, documents)
        timings["ingestion_cache_write_seconds"] += perf_counter() - started

    def cache_get_value(key: str) -> Any | None:
        started = perf_counter()
        value = cache.get(key)
        timings["ingestion_cache_read_seconds"] += perf_counter() - started
        return value

    def cache_put_value(key: str, value: Any) -> None:
        started = perf_counter()
        cache.put(key, value)
        timings["ingestion_cache_write_seconds"] += perf_counter() - started

    def rebase_source_metadata(documents: list[Document]) -> list[Document]:
        rebased = []
        for document in documents:
            metadata = deepcopy(document.metadata)
            metadata["source"] = source
            metadata["source_filename"] = path.name
            rebased.append(
                Document(
                    id=document.id,
                    page_content=document.page_content,
                    metadata=metadata,
                )
            )
        return rebased

    def result_from_state(state: dict[str, Any]) -> IngestionResult:
        return IngestionResult(
            source=source,
            filename=path.name,
            page_count=int(state["page_count"]),
            empty_page_count=int(state["empty_page_count"]),
            chunk_count=int(state["chunk_count"]),
            upserted_point_count=int(state["upserted_point_count"]),
            extraction_method_counts={
                str(key): int(value)
                for key, value in state["extraction_method_counts"].items()
            },
        )

    def cache_state_for(result: IngestionResult, point_ids: list[str], *, characters: int, ocr_pages: int) -> dict[str, Any]:
        return {
            "document_id": document_id,
            "point_ids": point_ids,
            "page_count": result.page_count,
            "empty_page_count": result.empty_page_count,
            "chunk_count": result.chunk_count,
            "upserted_point_count": result.upserted_point_count,
            "extraction_method_counts": result.extraction_method_counts,
            "extracted_character_count": characters,
            "ocr_page_count": ocr_pages,
        }

    cache_lookup_started = perf_counter()
    indexed_state = cache_get_value(indexed_state_key)
    timings["cache_index_state_lookup_seconds"] = perf_counter() - cache_lookup_started
    if isinstance(indexed_state, dict) and indexed_state.get("document_id") == document_id:
        cached_point_ids = indexed_state.get("point_ids")
        if (
            isinstance(cached_point_ids, list)
            and all(isinstance(point_id, str) for point_id in cached_point_ids)
            and isinstance(indexed_state.get("extraction_method_counts"), dict)
        ):
            cached_client = qdrant_client
            owns_cached_client = cached_client is None
            try:
                if cached_point_ids and cached_client is None:
                    qdrant_open_started = perf_counter()
                    cached_client = open_qdrant(store_settings)
                    timings["qdrant_client_open_seconds"] += perf_counter() - qdrant_open_started
                if not cached_point_ids:
                    indexed_points_still_exist = True
                elif cached_client is not None:
                    index_check_started = perf_counter()
                    indexed_points_still_exist = point_ids_exist(
                        cached_client,
                        cached_point_ids,
                        store_settings,
                    )
                    timings["qdrant_index_check_seconds"] += perf_counter() - index_check_started
                else:
                    indexed_points_still_exist = False
            finally:
                if owns_cached_client and cached_client is not None:
                    cached_client.close()
            if indexed_points_still_exist:
                cached_result = result_from_state(indexed_state)
                timings.update(
                    pdf_cache_hit=1,
                    preprocessed_cache_hit=1,
                    chunk_cache_hit=1,
                    index_cache_hit=1,
                    page_count=cached_result.page_count,
                    extracted_character_count=int(indexed_state.get("extracted_character_count", 0)),
                    ocr_page_count=int(indexed_state.get("ocr_page_count", 0)),
                    chunk_count=cached_result.chunk_count,
                    upserted_point_count=cached_result.upserted_point_count,
                    embedding_batch_size=embed_settings.batch_size,
                    embedding_batch_count=0,
                    cache_hit=1,
                    total_ingestion_seconds=perf_counter() - ingestion_started,
                )
                log_performance(
                    logger,
                    "ingestion_complete",
                    document_id=document_id,
                    filename=path.name,
                    extraction_method_counts=cached_result.extraction_method_counts,
                    **timings,
                )
                return cached_result

    extraction_started = perf_counter()
    pages = cache_get_documents(extracted_pages_key)
    pages_cache_hit = pages is not None
    if pages is None:
        pages = load_pdf(
            path,
            ocr_language=ocr_language,
            timing_callback=record_stage_timing,
        )
        timings["pdf_extraction_seconds"] = perf_counter() - extraction_started
        cache_put_documents(extracted_pages_key, pages)
    pages = rebase_source_metadata(pages)
    timings["pdf_cache_hit"] = int(pages_cache_hit)
    timings["page_count"] = len(pages)
    timings["extracted_character_count"] = sum(len(page.page_content) for page in pages)
    timings["ocr_page_count"] = sum(
        page.metadata.get("extraction_method") == "ocr" for page in pages
    )

    preprocessing_started = perf_counter()
    processed_pages = cache_get_documents(processed_pages_key)
    preprocessed_cache_hit = processed_pages is not None
    if processed_pages is None:
        corrected_pages = apply_document_corrections(
            pages,
            source_filename=path.name,
            document_sha256=document_id,
            corrections=ocr_corrections,
        )
        processed_pages = preprocess_documents(corrected_pages)
        cache_put_documents(processed_pages_key, processed_pages)
    processed_pages = rebase_source_metadata(processed_pages)
    timings["text_preprocessing_seconds"] = perf_counter() - preprocessing_started
    timings["preprocessed_cache_hit"] = int(preprocessed_cache_hit)

    has_text = any(page.page_content.strip() for page in processed_pages)
    model = embedding_model
    chunking_started = perf_counter()
    chunks = cache_get_documents(chunk_cache_key)
    chunk_cache_hit = chunks is not None
    if chunks is None:
        if has_text:
            if model is None:
                model_load_started = perf_counter()
                model = load_embedding_model(embed_settings)
                timings["embedding_model_load_seconds"] = perf_counter() - model_load_started
            tokenizer = get_embedding_tokenizer(model)
            chunks = chunk_documents(
                processed_pages,
                tokenizer=tokenizer,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                timing_callback=record_stage_timing,
            )
        else:
            chunks = []
        cache_put_documents(chunk_cache_key, chunks)
    chunks = rebase_source_metadata(chunks)
    timings["chunking_seconds"] = perf_counter() - chunking_started
    timings["chunk_cache_hit"] = int(chunk_cache_hit)
    timings["chunk_count"] = len(chunks)
    extraction_methods = Counter(
        str(page.metadata.get("extraction_method", "unknown")) for page in pages
    )

    if not chunks:
        result = IngestionResult(
            source=source,
            filename=path.name,
            page_count=len(pages),
            empty_page_count=sum(not page.page_content.strip() for page in pages),
            chunk_count=0,
            upserted_point_count=0,
            extraction_method_counts=dict(extraction_methods),
        )
        cache_put_value(
            indexed_state_key,
            cache_state_for(result, [], characters=timings["extracted_character_count"], ocr_pages=timings["ocr_page_count"]),
        )
        timings.update(
            upserted_point_count=0,
            embedding_batch_size=embed_settings.batch_size,
            embedding_batch_count=0,
            cache_hit=int(pages_cache_hit or preprocessed_cache_hit or chunk_cache_hit),
            total_ingestion_seconds=perf_counter() - ingestion_started,
        )
        log_performance(
            logger,
            "ingestion_complete",
            document_id=document_id,
            filename=path.name,
            extraction_method_counts=dict(extraction_methods),
            **timings,
        )
        return result

    client = qdrant_client
    owns_client = client is None
    point_ids = chunk_point_ids(document_id, chunks)
    if chunk_cache_hit:
        try:
            if client is None:
                qdrant_open_started = perf_counter()
                client = open_qdrant(store_settings)
                timings["qdrant_client_open_seconds"] += perf_counter() - qdrant_open_started
            index_check_started = perf_counter()
            already_indexed = point_ids_exist(client, point_ids, store_settings)
            timings["qdrant_index_check_seconds"] += perf_counter() - index_check_started
            if already_indexed:
                has_cached_corrections = any(
                    chunk.metadata.get("ocr_corrections_applied") for chunk in chunks
                )
                if has_cached_corrections:
                    verify_indexed_chunks(
                        client,
                        chunks,
                        point_ids,
                        document_id,
                        store_settings,
                    )
                    # A prior attempt may have upserted the replacement IDs but
                    # failed while removing stale IDs. Complete cleanup on retry
                    # unless a multi-document migration explicitly defers it.
                    if remove_stale_points:
                        remove_stale_document_points(
                            client,
                            document_id,
                            point_ids,
                            store_settings,
                        )
                result = IngestionResult(
                    source=source,
                    filename=path.name,
                    page_count=len(pages),
                    empty_page_count=sum(not page.page_content.strip() for page in pages),
                    chunk_count=len(chunks),
                    upserted_point_count=len(point_ids),
                    extraction_method_counts=dict(extraction_methods),
                )
                if remove_stale_points:
                    cache_put_value(
                        indexed_state_key,
                        cache_state_for(
                            result,
                            point_ids,
                            characters=timings["extracted_character_count"],
                            ocr_pages=timings["ocr_page_count"],
                        ),
                    )
                timings.update(
                    upserted_point_count=len(point_ids),
                    embedding_batch_size=embed_settings.batch_size,
                    embedding_batch_count=0,
                    cache_hit=1,
                    total_ingestion_seconds=perf_counter() - ingestion_started,
                )
                log_performance(
                    logger,
                    "ingestion_complete",
                    document_id=document_id,
                    filename=path.name,
                    extraction_method_counts=dict(extraction_methods),
                    **timings,
                )
                if owns_client and client is not None:
                    client.close()
                return result
        except Exception:
            if owns_client and client is not None:
                client.close()
            raise

    point_ids = chunk_point_ids(document_id, chunks)
    has_manual_corrections = any(
        chunk.metadata.get("ocr_corrections_applied") for chunk in chunks
    )
    reused_vectors: dict[str, list[float]] = {}
    client = qdrant_client
    owns_client = client is None
    if has_manual_corrections:
        # Reuse unchanged vectors by deterministic ID; changed chunks are
        # re-embedded. This keeps a correction migration proportional to the
        # affected passages instead of the full PDF's chunk count.
        if client is None:
            qdrant_open_started = perf_counter()
            client = open_qdrant(store_settings)
            timings["qdrant_client_open_seconds"] += perf_counter() - qdrant_open_started
        reuse_started = perf_counter()
        try:
            reused_vectors = existing_chunk_vectors(
                client,
                chunks,
                point_ids,
                store_settings,
            )
        except Exception:
            if owns_client and client is not None:
                client.close()
            raise
        timings["embedding_reuse_seconds"] = perf_counter() - reuse_started

    missing_indices = [
        index for index, point_id in enumerate(point_ids)
        if point_id not in reused_vectors
    ]
    missing_chunks = [chunks[index] for index in missing_indices]
    try:
        if missing_chunks:
            # Do not initialize the heavyweight embedder if unchanged vectors cover
            # every rebuilt chunk.
            if model is None:
                model_load_started = perf_counter()
                model = load_embedding_model(embed_settings)
                timings["embedding_model_load_seconds"] = perf_counter() - model_load_started
            embedding_started = perf_counter()
            new_vectors = embed_chunks(
                missing_chunks,
                model,
                batch_size=embed_settings.batch_size,
                expected_dimension=embed_settings.vector_size,
            )
            timings["embedding_generation_seconds"] = perf_counter() - embedding_started
            for index, vector in zip(missing_indices, new_vectors, strict=True):
                reused_vectors[point_ids[index]] = vector
    except Exception:
        if owns_client and client is not None:
            client.close()
        raise
    vectors = [reused_vectors[point_id] for point_id in point_ids]
    timings["embedding_batch_size"] = embed_settings.batch_size
    timings["embedding_batch_count"] = math.ceil(len(missing_chunks) / embed_settings.batch_size)
    timings["embedding_reused_chunk_count"] = len(chunks) - len(missing_chunks)

    try:
        if client is None:
            qdrant_open_started = perf_counter()
            client = open_qdrant(store_settings)
            timings["qdrant_client_open_seconds"] += perf_counter() - qdrant_open_started
        insertion_started = perf_counter()
        point_ids = insert_embedded_chunks(
            client,
            chunks,
            vectors,
            path,
            config=store_settings,
            document_id=document_id,
        )
        stale_point_count = 0
        if has_manual_corrections:
            verification_started = perf_counter()
            try:
                verify_indexed_chunks(
                    client,
                    chunks,
                    point_ids,
                    document_id,
                    store_settings,
                )
            except Exception as error:
                timings["qdrant_upsert_verification_seconds"] = (
                    perf_counter() - verification_started
                )
                raise RuntimeError(
                    "Qdrant replacement verification failed; stale OCR points were retained"
                ) from error
            timings["qdrant_upsert_verification_seconds"] = (
                perf_counter() - verification_started
            )
            if remove_stale_points:
                stale_point_count = remove_stale_document_points(
                    client,
                    document_id,
                    point_ids,
                    store_settings,
                )
        timings["qdrant_insertion_seconds"] = perf_counter() - insertion_started
    finally:
        if owns_client and client is not None:
            client.close()

    result = IngestionResult(
        source=source,
        filename=path.name,
        page_count=len(pages),
        empty_page_count=sum(not page.page_content.strip() for page in pages),
        chunk_count=len(chunks),
        upserted_point_count=len(point_ids),
        extraction_method_counts=dict(extraction_methods),
    )
    if remove_stale_points:
        cache_put_value(
            indexed_state_key,
            cache_state_for(
                result,
                point_ids,
                characters=timings["extracted_character_count"],
                ocr_pages=timings["ocr_page_count"],
            ),
        )
    timings["upserted_point_count"] = len(point_ids)
    timings["stale_point_count_removed"] = stale_point_count
    timings["cache_hit"] = int(pages_cache_hit or preprocessed_cache_hit or chunk_cache_hit)
    timings["total_ingestion_seconds"] = perf_counter() - ingestion_started
    log_performance(
        logger,
        "ingestion_complete",
        document_id=document_id,
        filename=path.name,
        extraction_method_counts=dict(extraction_methods),
        **timings,
    )
    return result


def answer_question(
    question: str,
    *,
    embedding_model: Any | None = None,
    qdrant_client: QdrantClient | None = None,
    embedding_config: EmbeddingConfig | None = None,
    qdrant_config: QdrantConfig | None = None,
    generation_config: GenerationConfig | None = None,
    top_k: int = 10,
    minimum_retrieval_score: float | None = None,
    lexical_rerank_weight: float | None = None,
    source: str | None = None,
    max_context_chars: int | None = None,
    duplicate_similarity_threshold: float = 0.90,
    request_id: str | None = None,
) -> QuestionAnswerResult:
    """Retrieve evidence, build citation-aware context, and generate an answer."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must contain non-whitespace text")

    request_id = request_id or uuid.uuid4().hex
    answer_started = perf_counter()
    timings: dict[str, float] = {}
    generation_settings = generation_config or GenerationConfig.from_env()
    if minimum_retrieval_score is None:
        try:
            minimum_retrieval_score = float(os.getenv("NEPRAG_RETRIEVAL_MIN_SCORE", "0.25"))
        except ValueError as error:
            raise ValueError("NEPRAG_RETRIEVAL_MIN_SCORE must be a cosine score in [-1, 1]") from error
    if lexical_rerank_weight is None:
        try:
            lexical_rerank_weight = float(os.getenv("NEPRAG_RETRIEVAL_LEXICAL_WEIGHT", "0.20"))
        except ValueError as error:
            raise ValueError("NEPRAG_RETRIEVAL_LEXICAL_WEIGHT must be non-negative") from error
    embed_settings = embedding_config or EmbeddingConfig.from_env()
    store_settings = _resolve_qdrant_config(embed_settings, qdrant_config)
    model = (
        embedding_model
        if embedding_model is not None
        else load_embedding_model(embed_settings)
    )
    owns_client = qdrant_client is None
    client = qdrant_client
    try:
        if client is None:
            client = open_qdrant(store_settings)
        retrieved = semantic_search(
            question,
            client,
            model,
            top_k=top_k,
            minimum_score=minimum_retrieval_score,
            source=source,
            config=store_settings,
            timings=timings,
        )
        correction_started = perf_counter()
        retrieved = apply_retrieval_corrections(
            retrieved,
            load_ocr_corrections(),
        )
        timings["ocr_correction_seconds"] = perf_counter() - correction_started
        reranking_started = perf_counter()
        retrieved = rerank_by_lexical_overlap(
            question,
            retrieved,
            weight=lexical_rerank_weight,
        )
        timings["lexical_reranking_seconds"] = perf_counter() - reranking_started
        context_started = perf_counter()
        context = build_context(
            retrieved,
            max_chars=(
                generation_settings.max_context_chars
                if max_context_chars is None
                else max_context_chars
            ),
            duplicate_similarity_threshold=duplicate_similarity_threshold,
        )
        timings["context_construction_seconds"] = perf_counter() - context_started
        generation_started = perf_counter()
        generated = generate_answer(
            question,
            context,
            config=generation_settings,
        )
        timings["llm_generation_seconds"] = perf_counter() - generation_started
    finally:
        if owns_client and client is not None:
            client.close()

    timings["pipeline_question_answering_seconds"] = perf_counter() - answer_started
    response_metadata = generated.response_metadata
    for timing_field in ("prompt_preparation_seconds", "model_invocation_seconds"):
        value = response_metadata.get(timing_field)
        if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
            timings[timing_field] = float(value)
    generation_fields = _local_generation_performance_fields(response_metadata)
    generation_tokens = generation_fields.get("llama_cpp_generated_tokens")
    generation_seconds = generation_fields.get("llama_cpp_generation_eval_seconds")
    if generation_seconds is None:
        generation_seconds = timings.get("model_invocation_seconds")
    if (
        isinstance(generation_tokens, (int, float))
        and isinstance(generation_seconds, (int, float))
        and generation_seconds > 0
    ):
        generation_fields["llama_cpp_generated_tokens_per_second_estimate"] = (
            generation_tokens / generation_seconds
        )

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
        **generation_fields,
    )

    return QuestionAnswerResult(
        question=question,
        answer=generated.answer,
        citations_used=generated.citations_used,
        source_references=context.sources,
        retrieved_results=tuple(retrieved),
        retrieval_metadata={
            "top_k": top_k,
            "minimum_score": minimum_retrieval_score,
            "lexical_rerank_weight": lexical_rerank_weight,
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
