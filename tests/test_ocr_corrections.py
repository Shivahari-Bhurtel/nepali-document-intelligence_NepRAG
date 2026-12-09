"""Tests for source-scoped, non-destructive OCR correction overlays."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from neprag.ocr_corrections import (
    OCRCorrection,
    OCRCorrectionError,
    apply_document_corrections,
    apply_retrieval_corrections,
    load_ocr_corrections,
)
from neprag.retrieval import RetrievalResult


DOCUMENT_HASH = "a" * 64


def result(
    text: str = "तव चम्पा उपलँदै, नाच्दै कोठाबाट बाहिर निस्किन्।",
    *,
    filename: str = "champa_print.pdf",
    page: int = 10,
    document_hash: str = DOCUMENT_HASH,
) -> RetrievalResult:
    metadata = {
        "source_filename": filename,
        "document_id": document_hash,
        "page": page,
        "quality_flags": ["ocr_used"],
    }
    return RetrievalResult(
        page_content=text,
        source=f"/data/raw/{filename}",
        page=page,
        printed_page=None,
        chunk_index=18,
        extraction_method="ocr",
        extraction_quality="ocr_needs_review",
        review_required=True,
        quality_flags=["ocr_used"],
        score=0.8,
        metadata=metadata,
        point_id="point-18",
    )


def correction(**overrides: object) -> OCRCorrection:
    values: dict[str, object] = {
        "correction_id": "TEST-1",
        "source_filename": "champa_print.pdf",
        "document_sha256": DOCUMENT_HASH,
        "physical_page": 10,
        "original_text": "तव चम्पा उपलँदै",
        "corrected_text": "तब चम्पा उफ्रँदै",
        "reason": "Verified visual transcription",
        "verification_source": "page 10",
    }
    values.update(overrides)
    return OCRCorrection(**values)  # type: ignore[arg-type]


class OCRCorrectionTests(unittest.TestCase):
    def test_loads_manifest_records(self) -> None:
        path = (
            Path(__file__).resolve().parents[1]
            / "data"
            / "corrections"
            / "ocr_corrections.jsonl"
        )
        records = load_ocr_corrections(path)
        self.assertEqual(len(records), 3)
        self.assertEqual(records[0].physical_page, 10)
        self.assertEqual(records[0].correction_method, "manual")

    def test_rejects_bad_manifest_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corrections.jsonl"
            path.write_text("{not json}\n", encoding="utf-8")
            with self.assertRaises(OCRCorrectionError):
                load_ocr_corrections(path)

    def test_applies_only_exact_matching_source_page_and_hash(self) -> None:
        original = result()
        corrected = apply_retrieval_corrections([original], [correction()])[0]
        self.assertIn("तब चम्पा उफ्रँदै", corrected.page_content)
        self.assertNotIn("तव चम्पा उपलँदै", corrected.page_content)
        self.assertEqual(corrected.point_id, original.point_id)
        self.assertEqual(corrected.chunk_index, original.chunk_index)
        self.assertEqual(corrected.metadata["ocr_corrections_applied"], ["TEST-1"])
        self.assertEqual(corrected.extraction_quality, "ocr_corrected_needs_review")
        self.assertTrue(corrected.review_required)
        self.assertIn("manual_ocr_correction", corrected.quality_flags)
        self.assertEqual(original.page_content, "तव चम्पा उपलँदै, नाच्दै कोठाबाट बाहिर निस्किन्।")

    def test_corrects_page_documents_before_chunking_and_keeps_review_metadata(self) -> None:
        from langchain_core.documents import Document

        page = Document(
            page_content="अंश।\nतव चम्पा उपलँदै,\nनाच्दै कोठाबाट बाहिर निस्किन्‌",
            metadata={"source_filename": "champa_print.pdf", "page": 10, "review_required": True},
        )
        corrected = apply_document_corrections(
            [page],
            source_filename="champa_print.pdf",
            document_sha256=DOCUMENT_HASH,
            corrections=[
                correction(
                    original_text="तव चम्पा उपलँदै,\nनाच्दै कोठाबाट बाहिर निस्किन्‌",
                    corrected_text="तब चम्पा उफ्रँदै,\nनाच्दै कोठाबाट बाहिर निस्किन्‌",
                )
            ],
        )[0]
        self.assertIn("तब चम्पा उफ्रँदै", corrected.page_content)
        self.assertEqual(corrected.metadata["page"], 10)
        self.assertTrue(corrected.metadata["review_required"])
        self.assertIn("manual_ocr_correction", corrected.metadata["quality_flags"])
        self.assertEqual(page.page_content, "अंश।\nतव चम्पा उपलँदै,\nनाच्दै कोठाबाट बाहिर निस्किन्‌")

    def test_does_not_apply_when_document_hash_or_page_differs(self) -> None:
        items = [
            result(document_hash="b" * 64),
            result(page=11),
            result(filename="other.pdf"),
        ]
        actual = apply_retrieval_corrections(items, [correction()])
        self.assertEqual([item.page_content for item in actual], [item.page_content for item in items])
        self.assertTrue(all("ocr_corrections_applied" not in item.metadata for item in actual))

    def test_does_not_change_a_chunk_that_does_not_contain_old_text(self) -> None:
        item = result("अर्को पृष्ठांश।")
        corrected = apply_retrieval_corrections([item], [correction()])[0]
        self.assertIs(corrected, item)

    def test_prefix_correction_is_idempotent(self) -> None:
        item = result("लेखक लक्ष्मीप्रसाद देवकोटा", filename="shak.pdf", page=2)
        prefix_fix = correction(
            correction_id="AUTHOR",
            source_filename="shak.pdf",
            physical_page=2,
            original_text="लक्ष्मीप्रसाद देवकोट",
            corrected_text="लक्ष्मीप्रसाद देवकोटा",
        )
        corrected = apply_retrieval_corrections([item], [prefix_fix])[0]
        self.assertEqual(corrected.page_content, item.page_content)
        self.assertNotIn("ocr_corrections_applied", corrected.metadata)

    def test_rejects_ambiguous_duplicate_match_in_one_chunk(self) -> None:
        item = result("तव चम्पा उपलँदै र फेरि तव चम्पा उपलँदै।")
        with self.assertRaises(OCRCorrectionError):
            apply_retrieval_corrections([item], [correction()])


if __name__ == "__main__":
    unittest.main()
