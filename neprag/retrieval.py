"""Dense semantic search over NepRAG's local Qdrant collection."""

from __future__ import annotations

import math
import re
import unicodedata
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient, models

from neprag.qdrant_store import QdrantConfig
from neprag.corpus import SUPPORTED_BOOK_DOCUMENT_IDS, SUPPORTED_BOOK_FILENAMES
from neprag.text_preprocessing import preprocess_text


_LEXICAL_WORD_PATTERN = re.compile(r"[\u0900-\u0963\u0966-\u097f]+|[a-z]{3,}", re.IGNORECASE)
_QUERY_STOPWORDS = {
    "यो", "त्यो", "तथा", "र", "वा", "मा", "ले", "को", "का", "की", "लाई",
    "बाट", "सँग", "छन्", "छ", "थियो", "थिइन्", "कुन", "के", "कहाँ", "किन",
    "कसले", "कसलाई", "हो", "हुन्छ", "गर्छ", "बारे", "बताउनुहोस्",
    "the", "and", "for", "with", "from", "was", "were", "are", "is", "what",
    "where", "when", "which", "who", "about", "tell",
}
_PAGE_HINT_PATTERN = re.compile(
    r"(?:पृष्ठ|पाना|page|pg\.?)\s*(?:नं\.?|no\.?)?\s*[:#-]?\s*([0-9०-९]+)",
    re.IGNORECASE,
)
_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def extract_page_number_hint(query: str) -> int | None:
    """Return an explicitly mentioned page number, accepting Nepali digits."""
    match = _PAGE_HINT_PATTERN.search(preprocess_text(query))
    if match is None:
        return None
    try:
        page_number = int(match.group(1).translate(_DEVANAGARI_DIGITS))
    except ValueError:
        return None
    return page_number if page_number > 0 else None


def _lexical_terms(text: str) -> list[str]:
    return [
        token.casefold()
        for token in _LEXICAL_WORD_PATTERN.findall(unicodedata.normalize("NFC", text))
        if token.casefold() not in _QUERY_STOPWORDS
    ]


def split_multi_part_query(query: str) -> tuple[str, ...]:
    """Return independent clauses from explicitly multi-part questions.

    This deterministic decomposition is limited to punctuation or clear
    conjunction boundaries. It keeps the original question intact for the
    primary search and generation prompt; callers use these clauses only as
    additional retrieval queries.
    """
    normalized = preprocess_text(query)
    parts = re.split(r"\s*[,;]\s*|\s+(?:र|तथा|and)\s+", normalized, flags=re.IGNORECASE)
    cleaned = [
        re.sub(r"^(?:र|तथा|and)\s+", "", part.strip(" \t\r\n?？।॥:;,-"), flags=re.IGNORECASE)
        for part in parts
        if part.strip()
    ]
    if len(cleaned) < 2 or len(cleaned) > 3:
        return ()
    if any(len(_lexical_terms(part)) < 2 for part in cleaned):
        return ()
    return tuple(cleaned)


def rerank_by_lexical_overlap(
    query: str,
    results: list[RetrievalResult],
    *,
    weight: float = 0.08,
) -> list[RetrievalResult]:
    """Rerank dense candidates with a small local query-term overlap signal."""
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("lexical rerank weight must be finite and non-negative")
    terms = _lexical_terms(preprocess_text(query))
    if not terms or weight == 0:
        return results

    def adjusted(result: RetrievalResult) -> tuple[float, float]:
        passage_terms = _lexical_terms(result.page_content)
        matched = sum(
            any(
                term == passage_term
                or (min(len(term), len(passage_term)) >= 3
                    and (term.startswith(passage_term) or passage_term.startswith(term)))
                for passage_term in passage_terms
            )
            for term in terms
        )
        return result.score + weight * matched / len(terms), result.score

    return sorted(results, key=adjusted, reverse=True)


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
    minimum_score: float | None = None,
    source: str | None = None,
    page_number_hint: int | None = None,
    config: QdrantConfig | None = None,
    timings: dict[str, float] | None = None,
) -> list[RetrievalResult]:
    """Embed a Nepali or English query and return its closest stored chunks.

    ``source`` matches the exact ``metadata.source`` value saved during PDF
    ingestion (normally the absolute path). Queries use the same conservative
    Unicode and whitespace normalization applied to the indexed document text.
    """
    if not isinstance(query, str):
        raise ValueError("query must contain non-whitespace text")
    normalized_query = preprocess_text(query)
    if not normalized_query:
        raise ValueError("query must contain non-whitespace text")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if minimum_score is not None and (
        not isinstance(minimum_score, (int, float))
        or isinstance(minimum_score, bool)
        or not math.isfinite(minimum_score)
        or not -1.0 <= minimum_score <= 1.0
    ):
        raise ValueError("minimum_score must be a finite cosine score in [-1, 1]")
    if source is not None and not source.strip():
        raise ValueError("source filter must not be empty")
    if page_number_hint is not None and (
        not isinstance(page_number_hint, int)
        or isinstance(page_number_hint, bool)
        or page_number_hint < 1
    ):
        raise ValueError("page_number_hint must be a positive integer")

    settings = config or QdrantConfig()
    embedding_started = perf_counter()
    try:
        vector = embedding_model.embed_query(normalized_query)
    finally:
        if timings is not None:
            timings["query_embedding_seconds"] = perf_counter() - embedding_started
    if len(vector) != settings.vector_size:
        raise ValueError(
            f"Query embedding has {len(vector)} dimensions; expected {settings.vector_size}"
        )
    if any(not math.isfinite(value) for value in vector):
        raise ValueError("Query embedding must contain only finite values")

    # Hard corpus boundary: legacy or unrelated indexed PDFs can never enter
    # application context, even if they remain in storage during cleanup.
    query_must = [
        models.FieldCondition(
            key="metadata.document_id",
            match=models.MatchAny(any=sorted(SUPPORTED_BOOK_DOCUMENT_IDS)),
        ),
        models.FieldCondition(
            key="metadata.source_filename",
            match=models.MatchAny(any=sorted(SUPPORTED_BOOK_FILENAMES)),
        )
    ]
    if source is not None:
        query_must.append(
            models.FieldCondition(
                key="metadata.source", match=models.MatchValue(value=source)
            )
        )
    query_filter = None
    if page_number_hint is not None:
        # A question about a printed page often refers to a paragraph that
        # continues across the page break. Include the requested page and its
        # immediate neighbors in both physical and printed-page numbering.
        candidate_pages = range(max(1, page_number_hint - 1), page_number_hint + 2)
        page_conditions = []
        for candidate_page in candidate_pages:
            devanagari_page = str(candidate_page).translate(
                str.maketrans("0123456789", "०१२३४५६७८९")
            )
            page_conditions.extend(
                [
                    models.FieldCondition(
                        key="metadata.page",
                        match=models.MatchValue(value=candidate_page),
                    ),
                    models.FieldCondition(
                        key="metadata.printed_page",
                        match=models.MatchValue(value=str(candidate_page)),
                    ),
                    models.FieldCondition(
                        key="metadata.printed_page",
                        match=models.MatchValue(value=devanagari_page),
                    ),
                ]
            )
        query_filter = models.Filter(
            must=query_must or None,
            should=page_conditions,
        )
    elif query_must:
        query_filter = models.Filter(must=query_must)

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
        score = float(point.score)
        if minimum_score is not None and score < minimum_score:
            continue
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
                score=score,
                metadata=metadata,
                point_id=str(point.id),
            )
        )
    return results
