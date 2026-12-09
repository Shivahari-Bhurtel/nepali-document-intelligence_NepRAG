"""Auditable, exact-match OCR corrections applied to retrieved context only.

The original PDF, extraction cache, and indexed vectors remain untouched. Each
patch is bound to a PDF content hash and physical page, and is applied only when
its original OCR text occurs exactly once in a retrieved passage.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from neprag.retrieval import RetrievalResult


DEFAULT_CORRECTIONS_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "corrections"
    / "ocr_corrections.jsonl"
)


class OCRCorrectionError(ValueError):
    """Raised when a correction record is malformed or ambiguously matches."""


@dataclass(frozen=True)
class OCRCorrection:
    correction_id: str
    source_filename: str
    document_sha256: str
    physical_page: int
    original_text: str
    corrected_text: str
    reason: str
    verification_source: str
    correction_method: str = "manual"


def load_ocr_corrections(
    path: str | Path = DEFAULT_CORRECTIONS_PATH,
) -> tuple[OCRCorrection, ...]:
    """Load and validate the small JSONL patch set; a missing file means none."""
    corrections_path = Path(path)
    if not corrections_path.exists():
        return ()

    corrections: list[OCRCorrection] = []
    identifiers: set[str] = set()
    with corrections_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                correction = OCRCorrection(**item)
            except (json.JSONDecodeError, TypeError) as error:
                raise OCRCorrectionError(
                    f"Invalid OCR correction at {corrections_path}:{line_number}"
                ) from error
            _validate_correction(correction, corrections_path, line_number)
            if correction.correction_id in identifiers:
                raise OCRCorrectionError(
                    f"Duplicate correction_id {correction.correction_id!r}"
                )
            identifiers.add(correction.correction_id)
            corrections.append(correction)
    return tuple(corrections)


def _validate_correction(
    correction: OCRCorrection, path: Path, line_number: int
) -> None:
    required_text = (
        correction.correction_id,
        correction.source_filename,
        correction.document_sha256,
        correction.original_text,
        correction.corrected_text,
        correction.reason,
        correction.verification_source,
    )
    if any(not isinstance(value, str) or not value.strip() for value in required_text):
        raise OCRCorrectionError(
            f"Missing required text in OCR correction at {path}:{line_number}"
        )
    if len(correction.document_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in correction.document_sha256
    ):
        raise OCRCorrectionError(
            f"Invalid SHA-256 in OCR correction at {path}:{line_number}"
        )
    if (
        not isinstance(correction.physical_page, int)
        or isinstance(correction.physical_page, bool)
        or correction.physical_page < 1
    ):
        raise OCRCorrectionError(
            f"Invalid physical_page in OCR correction at {path}:{line_number}"
        )
    if correction.original_text == correction.corrected_text:
        raise OCRCorrectionError(
            f"OCR correction has identical old and new text at {path}:{line_number}"
        )
    if correction.correction_method != "manual":
        raise OCRCorrectionError(
            f"Unsupported correction method at {path}:{line_number}"
        )


def apply_retrieval_corrections(
    results: Iterable[RetrievalResult],
    corrections: Iterable[OCRCorrection],
) -> list[RetrievalResult]:
    """Apply exact, page/hash-scoped patches without changing stored payloads."""
    correction_list = tuple(corrections)
    corrected_results: list[RetrievalResult] = []
    for result in results:
        text = result.page_content
        metadata: dict[str, Any] = dict(result.metadata or {})
        filename = metadata.get("source_filename")
        document_hash = metadata.get("document_id")
        page = result.page if result.page is not None else metadata.get("page")
        applied: list[str] = []

        if (
            isinstance(filename, str)
            and isinstance(document_hash, str)
            and isinstance(page, int)
            and not isinstance(page, bool)
        ):
            for correction in correction_list:
                if (
                    correction.source_filename != filename
                    or correction.document_sha256 != document_hash
                    or correction.physical_page != page
                ):
                    continue
                if correction.corrected_text in text:
                    continue
                count = text.count(correction.original_text)
                if count == 0:
                    continue
                if count != 1:
                    raise OCRCorrectionError(
                        f"Correction {correction.correction_id!r} matched {count} times "
                        f"in {filename} physical page {page}"
                    )
                text = text.replace(
                    correction.original_text, correction.corrected_text, 1
                )
                applied.append(correction.correction_id)

        if applied:
            metadata["ocr_corrections_applied"] = applied
            metadata["extraction_quality"] = "ocr_corrected_needs_review"
            flags = list(result.quality_flags or metadata.get("quality_flags") or [])
            if "manual_ocr_correction" not in flags:
                flags.append("manual_ocr_correction")
            metadata["quality_flags"] = flags
            corrected_results.append(
                replace(
                    result,
                    page_content=text,
                    extraction_quality="ocr_corrected_needs_review",
                    review_required=True,
                    quality_flags=flags,
                    metadata=metadata,
                )
            )
        else:
            corrected_results.append(result)
    return corrected_results


def apply_document_corrections(
    documents: Iterable[Document],
    *,
    source_filename: str,
    document_sha256: str,
    corrections: Iterable[OCRCorrection],
) -> list[Document]:
    """Correct extracted page Documents before preprocessing and chunking."""
    correction_list = tuple(corrections)
    corrected_documents: list[Document] = []
    for document in documents:
        if not isinstance(document, Document):
            raise TypeError("apply_document_corrections expects LangChain Documents")
        page = document.metadata.get("page")
        if not isinstance(page, int) or isinstance(page, bool):
            corrected_documents.append(document)
            continue

        text = document.page_content
        applied: list[str] = []
        for correction in correction_list:
            if (
                correction.source_filename != source_filename
                or correction.document_sha256 != document_sha256
                or correction.physical_page != page
            ):
                continue
            if correction.corrected_text in text:
                continue
            count = text.count(correction.original_text)
            if count == 0:
                continue
            if count != 1:
                raise OCRCorrectionError(
                    f"Correction {correction.correction_id!r} matched {count} times "
                    f"in {source_filename} physical page {page}"
                )
            text = text.replace(correction.original_text, correction.corrected_text, 1)
            applied.append(correction.correction_id)

        if not applied:
            corrected_documents.append(document)
            continue

        metadata = dict(document.metadata)
        metadata["ocr_corrections_applied"] = applied
        metadata["extraction_quality"] = "ocr_corrected_needs_review"
        metadata["review_required"] = True
        flags = list(metadata.get("quality_flags") or [])
        if "manual_ocr_correction" not in flags:
            flags.append("manual_ocr_correction")
        metadata["quality_flags"] = flags
        corrected_documents.append(
            Document(id=document.id, page_content=text, metadata=metadata)
        )
    return corrected_documents
