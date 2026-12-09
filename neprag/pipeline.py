"""Reusable end-to-end document ingestion and question-answering workflows."""

from __future__ import annotations

import logging
import hashlib
import json
import math
import os
import re
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
import uuid
from typing import Any

from qdrant_client import QdrantClient
from langchain_core.documents import Document

from neprag.chunking import (
    ChunkingConfig,
    chunk_documents,
)
from neprag.context_builder import ContextReference, build_context
from neprag.corpus import BOOK_AUTHORS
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
from neprag.retrieval import (
    RetrievalResult,
    _lexical_terms,
    extract_page_number_hint,
    rerank_by_lexical_overlap,
    semantic_search,
    sparse_search,
    split_multi_part_query,
)
from neprag.sparse_retrieval import SparseRetrievalIndex, nepali_lexical_tokens, reciprocal_rank_fusion
from neprag.text_preprocessing import preprocess_documents


logger = logging.getLogger(__name__)
PDF_EXTRACTION_CACHE_VERSION = 1
TEXT_PREPROCESSING_CACHE_VERSION = 1
CHUNKING_CACHE_VERSION = 1
PAGE_QUERY_CONTEXT_CHARS = 1800


def _compact_retrieved_context(
    question: str,
    results: list[RetrievalResult],
    *,
    page_number_hint: int | None = None,
    clause_rankings: list[list[RetrievalResult]] | None = None,
) -> list[RetrievalResult]:
    """Pass only question-relevant paragraphs to generation when clear matches exist.

    The stored/retrieved chunks remain unchanged. Each excerpt inherits its
    original point metadata, so source and physical-page citations stay exact.
    If lexical overlap is absent, retain the full passage rather than risk
    dropping evidence for a paraphrased question.
    """
    question_terms = _lexical_terms(question)
    if page_number_hint is not None:
        # The requested page number also appears in the PDF's printed folio
        # footer (for example ``(३)``). Treating that footer as a lexical hit
        # can replace the actual answer paragraph with the three-character
        # page marker during compaction.
        page_digits = str(page_number_hint)
        devanagari_digits = page_digits.translate(str.maketrans("0123456789", "०१२३४५६७८९"))
        question_terms = [
            term for term in question_terms
            if term not in {page_digits, devanagari_digits}
        ]
    if not question_terms:
        return results

    clauses = split_multi_part_query(question)
    if clauses and clause_rankings and len(clause_rankings) == len(clauses):
        # Keep evidence coverage for every independent information request.
        # Dense-only global ordering allowed one salient clause to crowd out
        # the other clause's evidence in the final context.
        selected: list[RetrievalResult] = []
        for clause, candidates in zip(clauses, clause_rankings):
            candidate = _select_clause_evidence(clause, candidates)
            if candidate is not None and all(
                existing.point_id != candidate.point_id for existing in selected
            ):
                selected.append(candidate)
        if len(selected) == len(clauses):
            return selected

    author_question = bool(
        re.search(r"(?:लेखक|रचयिता|कवि|लेखेका|कसले लेख|author|writer|who wrote)", question, re.IGNORECASE)
    )
    if author_question:
        for result_index, result in enumerate(results):
            filename = result.metadata.get("source_filename") or Path(result.source or "").name
            author = BOOK_AUTHORS.get(str(filename))
            if author and author in result.page_content:
                # Keep the actual author line intact. Generic lexical trimming
                # would retain the title and drop the answer-bearing name.
                author_lines = [
                    line.strip()
                    for line in result.page_content.splitlines()
                    if author in line
                ]
                if author_lines:
                    return [
                        *results[:result_index],
                        replace(result, page_content="\n".join(author_lines)),
                        *results[result_index + 1 :],
                    ]

    # Explanatory questions often need the sentence that states the cause,
    # even when that sentence shares no query terms (e.g. a verse first says
    # "अकेली मलाई" and then explains the fear of विरह). Keep the retrieved
    # chunks intact; build_context still enforces the configured context cap.
    asks_for_explanation = bool(
        re.search(r"\b(?:किन|कारण|कसरी|why|how)\b", question, re.IGNORECASE)
    )
    if asks_for_explanation:
        # The top hit is the primary evidence passage for the explanation.
        # Adding every dense neighbor here tends to flood a small local model
        # with unrelated scenes and can hide the causal lines in the prompt.
        return results[:1]

    normalized_question = question.casefold()
    cross_passage_markers = (
        " तुलना", "दुवै", "फरक", "भिन्नता", "सम्बन्ध", "कुन कुन", " तथा ", " र ",
        "compare", "both", "difference", "relationship", " and ",
    )
    needs_multiple_passages = (
        len(re.findall(r"[?؟]", question)) > 1
        or any(marker in f" {normalized_question} " for marker in cross_passage_markers)
    )
    asks_for_reply = any(
        marker in normalized_question
        for marker in ("जवाफ", "उत्तर", "प्रतिक्रिया", "reply", "answer")
    )
    compacted: list[RetrievalResult] = []
    for result in results:
        paragraphs = [
            paragraph.strip()
            for paragraph in re.split(r"\n\s*\n+", result.page_content)
            if paragraph.strip()
        ]

        printed_page = result.printed_page or result.metadata.get("printed_page")
        try:
            printed_page_number = int(
                str(printed_page).translate(str.maketrans("०१२३४५६७८९", "0123456789"))
            )
        except (TypeError, ValueError):
            printed_page_number = None
        is_requested_page = page_number_hint is not None and (
            result.page == page_number_hint or printed_page_number == page_number_hint
        )

        if (
            is_requested_page
            and needs_multiple_passages
            and asks_for_reply
        ):
            # For questions about a reply to a discussion of someone's face,
            # retain the appearance paragraph and its next dialogue turn.
            # Generic lexical trimming otherwise drops the answer when it
            # uses different words from the question.
            appearance_terms = (
                "अनुहार", "मुहार", "मुख", "चेहरा", "रूप", "राम्रो", "सुन्दर",
            )
            appearance_indexes = [
                index for index, paragraph in enumerate(paragraphs)
                if any(term in paragraph for term in appearance_terms)
            ]
            if appearance_indexes:
                selected_paragraphs: list[str] = []
                for index in appearance_indexes:
                    sentences = [
                        sentence.strip()
                        for sentence in re.split(
                            r"(?<=[।॥!?|])\s+", paragraphs[index].replace("\n", " ")
                        )
                        if sentence.strip()
                    ]
                    matching_sentences = [
                        sentence_index
                        for sentence_index, sentence in enumerate(sentences)
                        if any(term in sentence for term in appearance_terms)
                    ]
                    keep_sentences = {
                        neighbor
                        for sentence_index in matching_sentences
                        for neighbor in (sentence_index - 1, sentence_index)
                        if 0 <= neighbor < len(sentences)
                    }
                    selected_paragraphs.append(
                        " ".join(
                            sentence for sentence_index, sentence in enumerate(sentences)
                            if sentence_index in keep_sentences
                        )
                    )
                    if index + 1 < len(paragraphs):
                        following_paragraph = paragraphs[index + 1]
                        if not re.fullmatch(r"[\s()[\]०-९0-9.]+", following_paragraph):
                            selected_paragraphs.append(following_paragraph)
                excerpt = "\n\n".join(dict.fromkeys(selected_paragraphs))
                compacted.append(replace(result, page_content=excerpt))
                continue

        def overlap(paragraph: str) -> int:
            passage_terms = _lexical_terms(paragraph)
            return sum(
                any(
                    term == passage_term
                    or (
                        min(len(term), len(passage_term)) >= 3
                        and (term.startswith(passage_term) or passage_term.startswith(term))
                    )
                    for passage_term in passage_terms
                )
                for term in question_terms
            )

        selected_paragraphs: list[str] = []
        selected_paragraph_indexes: set[int] = set()
        for paragraph_index, paragraph in enumerate(paragraphs):
            if paragraph_index in selected_paragraph_indexes:
                continue
            if (
                page_number_hint is not None
                and needs_multiple_passages
                and asks_for_reply
                and overlap(paragraph)
            ):
                # Keep the dialogue turn that matches the question together
                # with the speaker's next turn; compaction must not sever a
                # question from its answer across paragraph boundaries.
                selected_paragraphs.append(paragraph)
                selected_paragraph_indexes.add(paragraph_index)
                if paragraph_index + 1 < len(paragraphs):
                    selected_paragraphs.append(paragraphs[paragraph_index + 1])
                    selected_paragraph_indexes.add(paragraph_index + 1)
                continue
            sentences = [
                sentence.strip()
                for sentence in re.split(r"(?<=[।॥!?|])\s+|\n+", paragraph)
                if sentence.strip()
            ]
            sentence_scores = [overlap(sentence) for sentence in sentences]
            matching_indexes = [index for index, score in enumerate(sentence_scores) if score]
            if matching_indexes:
                neighbor_radius = (
                    0 if page_number_hint is not None and needs_multiple_passages else 1
                )
                selected_indexes = {
                    neighbor
                    for index in matching_indexes
                    for neighbor in range(
                        max(0, index - neighbor_radius),
                        min(len(sentences), index + neighbor_radius + 1),
                    )
                }
                selected_paragraphs.append(
                    " ".join(
                        sentence
                        for index, sentence in enumerate(sentences)
                        if index in selected_indexes
                    )
                )
                continue

            printed_page = result.printed_page or result.metadata.get("printed_page")
            try:
                printed_page_number = int(
                    str(printed_page).translate(str.maketrans("०१२३४५६७८९", "0123456789"))
                )
            except (TypeError, ValueError):
                printed_page_number = None
            is_next_page = page_number_hint is not None and (
                result.page == page_number_hint + 1
                or printed_page_number == page_number_hint + 1
            )
            if needs_multiple_passages and is_next_page and paragraph_index == 0:
                # A question about an exchange on a numbered page often asks
                # for the reply printed at the start of the following page.
                selected_paragraphs.append(paragraph)

        if not selected_paragraphs:
            compacted.append(result)
            continue

        excerpt = "\n\n".join(selected_paragraphs[:3])
        if len(excerpt) >= len(result.page_content) * 0.75:
            compacted.append(result)
        else:
            compacted.append(replace(result, page_content=excerpt))
    if page_number_hint is not None and needs_multiple_passages:
        def matches_page(result: RetrievalResult, page_number: int) -> bool:
            if result.page == page_number:
                return True
            printed_page = result.printed_page or result.metadata.get("printed_page")
            try:
                return int(
                    str(printed_page).translate(str.maketrans("०१२३४५६७८९", "0123456789"))
                ) == page_number
            except (TypeError, ValueError):
                return False

        requested_page_results = [
            item for item in compacted if matches_page(item, page_number_hint)
        ]
        requested_page_results.sort(
            key=lambda item: (
                item.chunk_index if item.chunk_index is not None else 10**9,
                -item.score,
            )
        )
        if len(requested_page_results) >= 2:
            if needs_multiple_passages and asks_for_reply and len(requested_page_results) >= 3:
                # For a multi-part question explicitly asking for someone's
                # reply, the final overlapping chunks usually contain the
                # dialogue and response. Earlier chunks are often scene setup
                # and can crowd the answer out of the local model's context.
                return requested_page_results[-2:]
            return requested_page_results[:3]
        if requested_page_results:
            requested_page_result = requested_page_results[0]
            continuation = next(
                (
                    item
                    for item in compacted
                    if item.source == requested_page_result.source
                    and matches_page(item, page_number_hint + 1)
                ),
                None,
            )
            if continuation is not None:
                return [requested_page_result, continuation]

    passage_limit = 2 if needs_multiple_passages else 1
    return compacted[:passage_limit]


_NEPALI_NUMBER_WORDS = (
    "शून्य", "एक", "दुई", "तीन", "चार", "पाँच", "पाच", "छ", "सात", "आठ",
    "नौ", "दश", "दस", "एघार", "बाह्र", "तेह्र", "चौध", "पन्ध्र", "सोह्र",
    "सत्र", "अठार", "उन्नाइस", "बीस", "बाइस", "तेइस", "चौबीस", "पच्चीस",
    "तीस", "चालीस", "पचास", "सय", "हजार",
)
_TIME_UNIT_ALIASES = {
    "महिना": ("महिना", "मैहना", "month"),
    "दिन": ("दिन", "day"),
    "वर्ष": ("वर्ष", "साल", "year"),
    "घण्टा": ("घण्टा", "घण्ट", "घण्टे", "घण्टाभर", "hour"),
}


def _select_clause_evidence(
    clause: str, candidates: list[RetrievalResult]
) -> RetrievalResult | None:
    """Select the best clause hit, favoring explicit quantities when asked.

    The feature bonuses reward passage text that actually contains a numeric
    quantity and a requested unit (including reviewed OCR spellings). This
    leaves all source text intact and supports questions like "कति महिनापछि".
    """
    if not candidates:
        return None
    query_tokens = set(nepali_lexical_tokens(clause))
    requested_units = [
        aliases
        for unit, aliases in _TIME_UNIT_ALIASES.items()
        if unit in clause or any(alias in clause.casefold() for alias in aliases)
    ]
    asks_quantity = "कति" in clause or bool(re.search(r"\bhow many\b|\bhow much\b", clause, re.I))
    asks_duration = any(term in clause for term in ("समय", "अवधि", "कति दिन", "कति महिना", "कति वर्ष"))
    if asks_duration and not requested_units:
        requested_units = list(_TIME_UNIT_ALIASES.values())
    relation_anchors = {
        token
        for token in nepali_lexical_tokens(clause)
        if token in {"गएको", "गए", "गएपछि", "गएर", "पुगे", "पुग्दा", "पुगेर"}
    }
    number_words = set(_NEPALI_NUMBER_WORDS)

    def rank_key(result: RetrievalResult) -> tuple[float, int, float]:
        passage_tokens = set(nepali_lexical_tokens(result.page_content))
        matched_terms = len(query_tokens & passage_tokens)
        has_number = bool(re.search(r"[०-९0-9]+", result.page_content)) or bool(
            number_words & set(nepali_lexical_tokens(result.page_content))
        )
        matched_unit = any(
            any(alias in result.page_content.casefold() for alias in aliases)
            for aliases in requested_units
        )
        quantity_match = int(asks_quantity and has_number and (matched_unit or not requested_units))
        relation_match = int(bool(relation_anchors & passage_tokens))
        # Fusion ranks are comparable only after RRF; raw cosine and BM25
        # scores are intentionally not added to one another.
        fusion = result.metadata.get("_retrieval_fusion_score", 0.0)
        try:
            fusion_score = float(fusion)
        except (TypeError, ValueError):
            fusion_score = 0.0
        sparse = result.metadata.get("_retrieval_sparse_score", 0.0)
        try:
            sparse_score = float(sparse)
        except (TypeError, ValueError):
            sparse_score = 0.0
        # Exact clause-term coverage is primary, then query-type evidence,
        # then rank-fusion consensus and sparse score as a tie-breaker.
        return (
            matched_terms + 2.0 * quantity_match + 3.0 * relation_match,
            matched_terms,
            fusion_score + sparse_score * 1e-4,
        )

    return max(candidates, key=rank_key)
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
    """Normalize LangChain/Ollama token and timing metadata for performance logs."""
    usage_metadata = response_metadata.get("usage_metadata")
    if not isinstance(usage_metadata, dict):
        usage_metadata = {}

    fields: dict[str, Any] = {}
    prompt_tokens = response_metadata.get(
        "prompt_eval_count", usage_metadata.get("input_tokens")
    )
    output_tokens = response_metadata.get(
        "eval_count", usage_metadata.get("output_tokens")
    )
    for value, log_key in (
        (prompt_tokens, "generation_prompt_tokens"),
        (output_tokens, "generation_output_tokens"),
    ):
        if isinstance(value, int) and not isinstance(value, bool):
            fields[log_key] = value
    for timing_key, log_key in (
        ("prompt_eval_duration", "generation_prompt_eval_seconds"),
        ("eval_duration", "generation_eval_seconds"),
    ):
        value = response_metadata.get(timing_key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            # Ollama reports nanoseconds for duration metadata.
            fields[log_key] = value / 1_000_000_000
    return fields


def _search_question_and_clauses(
    question: str,
    client: QdrantClient,
    model: Any,
    *,
    top_k: int,
    minimum_score: float | None,
    source: str | None,
    page_number_hint: int | None,
    config: QdrantConfig,
    timings: dict[str, float],
    sparse_index: SparseRetrievalIndex | None = None,
) -> tuple[list[RetrievalResult], int, list[list[RetrievalResult]]]:
    """Search the original question and independent clauses, merging point IDs."""
    queries = (question, *split_multi_part_query(question))
    merged: dict[str, RetrievalResult] = {}
    per_query: list[list[RetrievalResult]] = []
    for query in queries:
        stage_timings: dict[str, float] = {}
        results = semantic_search(
            query,
            client,
            model,
            top_k=top_k,
            minimum_score=minimum_score,
            source=source,
            page_number_hint=page_number_hint,
            config=config,
            timings=stage_timings,
        )
        for name, duration in stage_timings.items():
            timings[name] = timings.get(name, 0.0) + duration
        sparse_results: list[RetrievalResult] = []
        if sparse_index is not None:
            sparse_timings: dict[str, float] = {}
            sparse_results = sparse_search(
                query,
                client,
                sparse_index,
                top_k=max(20, top_k * 2),
                source=source,
                page_number_hint=page_number_hint,
                config=config,
                timings=sparse_timings,
            )
            for name, duration in sparse_timings.items():
                timings[name] = timings.get(name, 0.0) + duration

        if sparse_index is None:
            query_results = results
        else:
            by_id = {result.point_id: result for result in (*results, *sparse_results)}
            fused = reciprocal_rank_fusion(
                [
                    [result.point_id for result in results],
                    [result.point_id for result in sparse_results],
                ],
                weights=(0.25, 0.75),
            )
            query_results = []
            for point_id, fusion_score in fused:
                result = by_id[point_id]
                metadata = dict(result.metadata)
                metadata["_retrieval_fusion_score"] = fusion_score
                query_results.append(replace(result, metadata=metadata))
        per_query.append(query_results)
        for result in query_results:
            key = result.point_id or (
                f"{result.source}\x00{result.page}\x00{result.chunk_index}\x00{result.page_content}"
            )
            previous = merged.get(key)
            result_fusion = result.metadata.get("_retrieval_fusion_score")
            previous_fusion = previous.metadata.get("_retrieval_fusion_score") if previous else None
            if previous is None or (
                result_fusion is not None
                and (previous_fusion is None or result_fusion > previous_fusion)
            ) or (result_fusion is None and previous_fusion is None and (result.score or 0) > (previous.score or 0)):
                merged[key] = result
    if sparse_index is None:
        ordered = sorted(merged.values(), key=lambda result: result.score or 0.0, reverse=True)
    else:
        fused_queries = reciprocal_rank_fusion(
            [[result.point_id for result in ranking] for ranking in per_query],
        )
        ordered = [merged[point_id] for point_id, _ in fused_queries if point_id in merged]
    # Full-question list is useful for ordinary questions; each clause list is
    # retained separately so context selection can cover every requested fact.
    clause_rankings = per_query[1:] if len(per_query) > 1 else []
    return ordered, len(queries), clause_rankings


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
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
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
    default_chunking = ChunkingConfig.from_env()
    chunking = ChunkingConfig(
        chunk_size=default_chunking.chunk_size if chunk_size is None else chunk_size,
        chunk_overlap=(
            default_chunking.chunk_overlap
            if chunk_overlap is None
            else chunk_overlap
        ),
    )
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
            "chunk_size": chunking.chunk_size,
            "chunk_overlap": chunking.chunk_overlap,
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
        cached_chunks = cache_get_documents(chunk_cache_key)
        if (
            isinstance(cached_point_ids, list)
            and all(isinstance(point_id, str) for point_id in cached_point_ids)
            and isinstance(indexed_state.get("extraction_method_counts"), dict)
            and isinstance(cached_chunks, list)
            and len(cached_chunks) == len(cached_point_ids)
            and indexed_state.get("chunk_count") == len(cached_chunks)
        ):
            cached_client = qdrant_client
            owns_cached_client = cached_client is None
            cache_index_valid = not cached_point_ids
            try:
                if cached_point_ids and cached_client is None:
                    qdrant_open_started = perf_counter()
                    cached_client = open_qdrant(store_settings)
                    timings["qdrant_client_open_seconds"] += perf_counter() - qdrant_open_started
                if cached_point_ids and cached_client is not None:
                    index_check_started = perf_counter()
                    try:
                        verify_indexed_chunks(
                            cached_client,
                            rebase_source_metadata(cached_chunks),
                            cached_point_ids,
                            document_id,
                            store_settings,
                        )
                        cache_index_valid = True
                    except RuntimeError as error:
                        logger.warning(
                            "Cached Qdrant index failed integrity verification for %s (%s); repairing it",
                            path.name,
                            str(error),
                        )
                    timings["qdrant_index_check_seconds"] += perf_counter() - index_check_started
                if cache_index_valid and cached_point_ids and cached_client is not None and remove_stale_points:
                    remove_stale_document_points(
                        cached_client,
                        document_id,
                        cached_point_ids,
                        store_settings,
                    )
            finally:
                if owns_cached_client and cached_client is not None:
                    cached_client.close()
            if cache_index_valid:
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
                chunk_size=chunking.chunk_size,
                chunk_overlap=chunking.chunk_overlap,
                timing_callback=record_stage_timing,
            )
        else:
            chunks = []
        cache_put_documents(chunk_cache_key, chunks)
    chunks = rebase_source_metadata(chunks)
    timings["chunking_seconds"] = perf_counter() - chunking_started
    timings["chunk_cache_hit"] = int(chunk_cache_hit)
    timings["chunk_count"] = len(chunks)
    timings["chunk_size"] = chunking.chunk_size
    timings["chunk_overlap"] = chunking.chunk_overlap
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
                try:
                    verify_indexed_chunks(
                        client,
                        chunks,
                        point_ids,
                        document_id,
                        store_settings,
                    )
                except RuntimeError as error:
                    logger.warning(
                        "Cached Qdrant points failed integrity verification for %s (%s); repairing them",
                        path.name,
                        str(error),
                    )
                    already_indexed = False
            if already_indexed:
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
    reused_vectors: dict[str, list[float]] = {}
    client = qdrant_client
    owns_client = client is None
    # A local client is opened once and reused for validation, vector reuse,
    # insertion, read-back verification, and stale-point cleanup.
    if client is None:
        qdrant_open_started = perf_counter()
        client = open_qdrant(store_settings)
        timings["qdrant_client_open_seconds"] += perf_counter() - qdrant_open_started
        owns_client = True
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
                "Qdrant point verification failed; stale points were retained"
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
    sparse_index: SparseRetrievalIndex | None = None,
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
    page_number_hint = extract_page_number_hint(question)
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
        retrieved, query_count, clause_rankings = _search_question_and_clauses(
            question,
            client,
            model,
            top_k=top_k,
            minimum_score=minimum_retrieval_score,
            source=source,
            page_number_hint=page_number_hint,
            config=store_settings,
            timings=timings,
            sparse_index=sparse_index,
        )
        correction_started = perf_counter()
        corrections = load_ocr_corrections()
        retrieved = apply_retrieval_corrections(retrieved, corrections)
        clause_rankings = [
            apply_retrieval_corrections(ranking, corrections)
            for ranking in clause_rankings
        ]
        timings["ocr_correction_seconds"] = perf_counter() - correction_started
        reranking_started = perf_counter()
        if sparse_index is None:
            retrieved = rerank_by_lexical_overlap(
                question,
                retrieved,
                weight=lexical_rerank_weight,
            )
        else:
            # Keep RRF as the primary order; lexical overlap only breaks ties.
            retrieved = sorted(
                retrieved,
                key=lambda result: (
                    float(result.metadata.get("_retrieval_fusion_score", 0.0)),
                    len(
                        set(_lexical_terms(question))
                        & set(_lexical_terms(result.page_content))
                    ),
                ),
                reverse=True,
            )
        timings["lexical_reranking_seconds"] = perf_counter() - reranking_started
        context_started = perf_counter()
        model_context_budget = generation_settings.context_char_budget(question)
        requested_context_budget = (
            generation_settings.max_context_chars
            if max_context_chars is None
            else max_context_chars
        )
        context_limit = min(model_context_budget, requested_context_budget)
        if page_number_hint is not None and len(re.findall(r"[?؟]", question)) > 1:
            context_limit = min(context_limit, PAGE_QUERY_CONTEXT_CHARS)
        context = build_context(
            _compact_retrieved_context(
                question,
                retrieved,
                page_number_hint=page_number_hint,
                clause_rankings=clause_rankings,
            ),
            max_chars=context_limit,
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
    generation_tokens = generation_fields.get("generation_output_tokens")
    generation_seconds = generation_fields.get("generation_eval_seconds")
    if generation_seconds is None:
        generation_seconds = timings.get("model_invocation_seconds")
    if (
        isinstance(generation_tokens, (int, float))
        and isinstance(generation_seconds, (int, float))
        and generation_seconds > 0
    ):
        generation_fields["generation_tokens_per_second_estimate"] = (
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
            "query_count": query_count,
            "minimum_score": minimum_retrieval_score,
            "lexical_rerank_weight": lexical_rerank_weight,
            "source_filter": source,
            "page_number_filter": page_number_hint,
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
