"""Tests for citation-preserving context construction."""

from __future__ import annotations

import unittest
from pathlib import Path

from neprag.retrieval import RetrievalResult
from neprag.context_builder import build_context


def result(
    text: str,
    *,
    source: str | None = "/books/shakuntala.pdf",
    page: int | None = 12,
    printed_page: str | None = "८",
    chunk_index: int | None = 4,
    metadata: dict | None = None,
    score: float = 0.8,
) -> RetrievalResult:
    return RetrievalResult(
        page_content=text,
        source=source,
        page=page,
        printed_page=printed_page,
        chunk_index=chunk_index,
        extraction_method="ocr",
        extraction_quality="ocr_needs_review",
        review_required=True,
        quality_flags=["ocr_used"],
        score=score,
        metadata=(metadata if metadata is not None else {
            "source": source,
            "source_filename": Path(source).name if source else None,
            "page": page,
            "printed_page": printed_page,
            "chunk_index": chunk_index,
            "extraction_method": "ocr",
            "extraction_quality": "ocr_needs_review",
            "review_required": True,
            "quality_flags": ["ocr_used"],
            "custom_field": "preserved",
        }),
        point_id=f"point-{chunk_index}",
    )


class ContextBuilderTests(unittest.TestCase):
    def test_formats_source_physical_page_and_printed_folio(self) -> None:
        built = build_context([result("शकुन्तला मालिनी नदीको किनारमा थिइन्।")])
        self.assertIn("[1] Source PDF: shakuntala.pdf", built.context)
        self.assertIn("Physical PDF page: 12", built.context)
        self.assertIn("Printed page: ८", built.context)
        self.assertIn("शकुन्तला मालिनी नदीको किनारमा थिइन्।", built.context)
        self.assertEqual(built.sources[0].physical_page, 12)
        self.assertEqual(built.sources[0].printed_page, "८")

    def test_preserves_nepali_and_english_text_exactly(self) -> None:
        nepali = "संयुक्त अक्षर, मात्रा र विरामचिह्न — जस्ताको तस्तै।"
        english = "English words, punctuation, and technical terms: Nepali embeddings."
        built = build_context([result(nepali), result(english, source="/books/champa.pdf", page=2)])
        self.assertIn(nepali, built.context)
        self.assertIn(english, built.context)
        self.assertEqual(built.sources[0].metadata["custom_field"], "preserved")

    def test_keeps_review_and_extraction_metadata_for_future_citations(self) -> None:
        built = build_context([result("पाठ")])
        reference = built.sources[0]
        self.assertEqual(reference.source, "/books/shakuntala.pdf")
        self.assertEqual(reference.extraction_method, "ocr")
        self.assertEqual(reference.extraction_quality, "ocr_needs_review")
        self.assertTrue(reference.review_required)
        self.assertEqual(reference.quality_flags, ["ocr_used"])
        self.assertEqual(reference.chunk_index, 4)
        self.assertEqual(reference.score, 0.8)
        self.assertEqual(reference.point_id, "point-4")
        self.assertEqual(reference.metadata["custom_field"], "preserved")

    def test_context_size_limit_skips_whole_passages_without_truncation(self) -> None:
        first = result("पहिलो passage")
        second = result("दोस्रो passage", source="/books/champa.pdf", page=3)
        one = build_context([first], max_chars=500)
        bounded = build_context([first, second], max_chars=len(one.context))
        self.assertEqual(bounded.context, one.context)
        self.assertLessEqual(bounded.character_count, bounded.max_chars)
        self.assertEqual(len(bounded.sources), 1)
        self.assertEqual(bounded.skipped_over_limit, 1)

    def test_skips_exact_and_near_duplicates_on_same_page(self) -> None:
        base = "यो एउटै पृष्ठको लामो मूल अंश हो। " * 12
        near_duplicate = base[:-4] + "अन्तिम फरक शब्द।"
        built = build_context(
            [
                result(base),
                result(base),
                result(near_duplicate, chunk_index=5),
                result("अर्को फरक अनुच्छेद।", chunk_index=6),
            ]
        )
        self.assertEqual(len(built.sources), 2)
        self.assertEqual(built.skipped_duplicates, 2)
        self.assertIn("अर्को फरक अनुच्छेद।", built.context)

    def test_does_not_deduplicate_across_different_source_pages(self) -> None:
        same_text = "बारम्बार आएको पद।"
        built = build_context(
            [
                result(same_text, source="/books/one.pdf", page=1),
                result(same_text, source="/books/two.pdf", page=1),
            ]
        )
        self.assertEqual(len(built.sources), 2)
        self.assertEqual(built.sources[0].source_filename, "one.pdf")
        self.assertEqual(built.sources[1].source_filename, "two.pdf")

    def test_missing_metadata_is_safe_and_does_not_guess_folio(self) -> None:
        item = result(
            "Metadata नभएको पाठ।",
            source=None,
            page=None,
            printed_page=None,
            metadata={},
        )
        built = build_context([item])
        self.assertIn("Source PDF: Unknown source", built.context)
        self.assertIn("Physical PDF page: unknown", built.context)
        self.assertNotIn("Printed page:", built.context)
        self.assertIsNone(built.sources[0].printed_page)

    def test_empty_results_produce_empty_structured_context(self) -> None:
        built = build_context([])
        self.assertEqual(built.context, "")
        self.assertEqual(built.sources, ())
        self.assertEqual(built.character_count, 0)

    def test_multiple_documents_have_stable_reference_numbers_and_order(self) -> None:
        items = [
            result("पहिलो", source="/books/a.pdf", page=1),
            result("Second", source="/books/b.pdf", page=2),
        ]
        first = build_context(items)
        second = build_context(items)
        self.assertEqual(first.context, second.context)
        self.assertEqual(
            [reference.reference_id for reference in first.sources], [1, 2]
        )
        self.assertLess(first.context.index("पहिलो"), first.context.index("Second"))

    def test_rejects_invalid_limits_and_unexpected_result_objects(self) -> None:
        with self.assertRaises(ValueError):
            build_context([], max_chars=0)
        with self.assertRaises(ValueError):
            build_context([], duplicate_similarity_threshold=1.1)
        with self.assertRaises(TypeError):
            build_context([object()])


if __name__ == "__main__":
    unittest.main()
