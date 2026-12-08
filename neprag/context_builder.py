"""Format retrieved passages as bounded context with explicit citations."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from neprag.retrieval import RetrievalResult


@dataclass(frozen=True)
class ContextConfig:
    """Context limits; sizes are Unicode character counts, not model tokens."""

    max_chars: int = 12_000
    duplicate_similarity_threshold: float = 0.90

    def __post_init__(self) -> None:
        if self.max_chars < 1:
            raise ValueError("max_chars must be at least 1")
        if not 0.0 < self.duplicate_similarity_threshold <= 1.0:
            raise ValueError("duplicate_similarity_threshold must be in (0, 1]")


@dataclass(frozen=True)
class ContextReference:
    """Citation fields for one passage included in the formatted context."""

    reference_id: int
    source: str | None
    source_filename: str | None
    physical_page: int | None
    printed_page: str | None
    chunk_index: int | None
    extraction_method: str | None
    extraction_quality: str | None
    review_required: bool | None
    quality_flags: list[str]
    score: float | None
    point_id: str | None
    metadata: dict[str, Any]


@dataclass(frozen=True)
class BuiltContext:
    """Formatted model context and the citations used to build it."""

    context: str
    sources: tuple[ContextReference, ...]
    skipped_duplicates: int
    skipped_over_limit: int
    max_chars: int

    @property
    def character_count(self) -> int:
        return len(self.context)


def _normalized_for_comparison(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip().casefold()


def _source_filename(source: str | None, metadata: dict[str, Any]) -> str | None:
    filename = metadata.get("source_filename")
    if filename:
        return str(filename)
    if source:
        return Path(source).name or source
    return None


def _reference_from_result(result: RetrievalResult, reference_id: int) -> ContextReference:
    metadata = deepcopy(result.metadata or {})
    source = result.source or metadata.get("source")
    physical_page = result.page if result.page is not None else metadata.get("page")
    printed_page = (
        result.printed_page
        if result.printed_page is not None
        else metadata.get("printed_page")
    )
    return ContextReference(
        reference_id=reference_id,
        source=str(source) if source is not None else None,
        source_filename=_source_filename(str(source) if source is not None else None, metadata),
        physical_page=physical_page,
        printed_page=str(printed_page) if printed_page is not None else None,
        chunk_index=(
            result.chunk_index
            if result.chunk_index is not None
            else metadata.get("chunk_index")
        ),
        extraction_method=result.extraction_method or metadata.get("extraction_method"),
        extraction_quality=result.extraction_quality or metadata.get("extraction_quality"),
        review_required=(
            result.review_required
            if result.review_required is not None
            else metadata.get("review_required")
        ),
        quality_flags=deepcopy(result.quality_flags or metadata.get("quality_flags") or []),
        score=result.score,
        point_id=result.point_id,
        metadata=metadata,
    )


def _format_passage(reference: ContextReference, text: str) -> str:
    filename = reference.source_filename or "Unknown source"
    page = (
        str(reference.physical_page)
        if reference.physical_page is not None
        else "unknown"
    )
    header = (
        f"[{reference.reference_id}] Source PDF: {filename}; "
        f"Physical PDF page: {page}"
    )
    if reference.printed_page is not None:
        header += f"; Printed page: {reference.printed_page}"
    return f"{header}\n{text}"


def build_context(
    results: Iterable[RetrievalResult],
    *,
    max_chars: int = 12_000,
    duplicate_similarity_threshold: float = 0.90,
) -> BuiltContext:
    """Build bounded context from retrieval results without changing their text.

    Results are considered in their supplied order, which is normally Qdrant's
    descending similarity order. Exact and near-duplicate passages are skipped
    only when their source and physical page match. A passage is included whole
    or omitted; text is never silently truncated.
    """
    config = ContextConfig(
        max_chars=max_chars,
        duplicate_similarity_threshold=duplicate_similarity_threshold,
    )
    blocks: list[str] = []
    references: list[ContextReference] = []
    included_texts: list[tuple[str | None, int | None, str]] = []
    skipped_duplicates = 0
    skipped_over_limit = 0

    for result in results:
        if not isinstance(result, RetrievalResult):
            raise TypeError("build_context expects RetrievalResult objects")
        text = result.page_content
        if not text or not text.strip():
            continue

        candidate = _reference_from_result(result, len(references) + 1)
        normalized = _normalized_for_comparison(text)
        is_duplicate = False
        if candidate.source is not None and candidate.physical_page is not None:
            for previous_source, previous_page, previous_text in included_texts:
                if (candidate.source, candidate.physical_page) != (
                    previous_source,
                    previous_page,
                ):
                    continue
                previous = _normalized_for_comparison(previous_text)
                if normalized == previous or SequenceMatcher(
                    None, normalized, previous, autojunk=False
                ).ratio() >= config.duplicate_similarity_threshold:
                    is_duplicate = True
                    break
        if is_duplicate:
            skipped_duplicates += 1
            continue

        block = _format_passage(candidate, text)
        proposed = "\n\n".join([*blocks, block])
        if len(proposed) > config.max_chars:
            skipped_over_limit += 1
            continue
        blocks.append(block)
        references.append(candidate)
        included_texts.append((candidate.source, candidate.physical_page, text))

    return BuiltContext(
        context="\n\n".join(blocks),
        sources=tuple(references),
        skipped_duplicates=skipped_duplicates,
        skipped_over_limit=skipped_over_limit,
        max_chars=config.max_chars,
    )
