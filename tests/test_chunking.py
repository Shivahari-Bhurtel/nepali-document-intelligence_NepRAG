"""Tests for tokenizer-aware page-isolated LangChain text chunking."""

import re
import unicodedata
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document

from neprag.chunking import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    MAX_CHUNK_SIZE,
    ChunkingConfig,
    chunk_documents,
)
from neprag.embedding import MAX_SEQUENCE_LENGTH
from neprag.pdf_loader import load_pdf
from neprag.text_preprocessing import preprocess_documents


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PDFS = PROJECT_ROOT / "data" / "raw"
PDF_FILES = (
    "champa_print.pdf",
    "LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf",
    "munamadan.pdf",
)
PAGE_COUNTS = {
    "champa_print.pdf": 56,
    "LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf": 378,
    "munamadan.pdf": 54,
}


class FakeNepaliTokenizer:
    """Small deterministic tokenizer double; production uses the loaded model tokenizer."""

    def __init__(self):
        self.calls = 0

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        self.calls += 1
        word_ids = list(range(len(re.findall(r"\S+", text))))
        return ([101] + word_ids + [102]) if add_special_tokens else word_ids


def make_page(page: int, text: str, **metadata) -> Document:
    return Document(
        page_content=text,
        metadata={
            "source": "/books/example.pdf",
            "source_filename": "example.pdf",
            "page": page,
            "printed_page": "७",
            "extraction_method": "ocr",
            "extraction_quality": "ocr_needs_review",
            "review_required": True,
            "quality_flags": ["control_character"],
            "ocr_language": "nep+eng",
            **metadata,
        },
    )


class ChunkingUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = FakeNepaliTokenizer()

    def test_default_budget_keeps_safe_margin_below_model_limit(self):
        self.assertEqual(DEFAULT_CHUNK_SIZE, 220)
        self.assertEqual(DEFAULT_CHUNK_OVERLAP, 40)
        self.assertLessEqual(MAX_CHUNK_SIZE, MAX_SEQUENCE_LENGTH - 16)

    def test_chunk_size_and_overlap_are_configurable_in_tokens(self):
        text = " ".join(f"शब्द{index}" for index in range(40))
        chunks = chunk_documents(
            [make_page(1, text)],
            tokenizer=self.tokenizer,
            chunk_size=10,
            chunk_overlap=3,
        )
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunk.metadata["chunk_token_count"] <= 10 for chunk in chunks))
        self.assertTrue(all(chunk.metadata["chunk_size"] == 10 for chunk in chunks))
        self.assertTrue(all(chunk.metadata["chunk_overlap"] == 3 for chunk in chunks))

    def test_uses_tokenizer_counts_instead_of_character_lengths(self):
        long_single_token = "क्ष" * 100
        chunks = chunk_documents(
            [make_page(1, f"{long_single_token} अर्को")],
            tokenizer=self.tokenizer,
            chunk_size=4,
            chunk_overlap=0,
        )
        self.assertEqual(len(chunks), 1)
        self.assertGreater(len(chunks[0].page_content), chunks[0].metadata["chunk_size"])
        self.assertEqual(chunks[0].metadata["chunk_token_count"], 4)
        self.assertGreater(self.tokenizer.calls, 0)

    def test_overlap_repeats_whole_words_between_adjacent_chunks(self):
        text = " ".join(f"शब्द{index}" for index in range(30))
        chunks = chunk_documents(
            [make_page(1, text)], tokenizer=self.tokenizer, chunk_size=10, chunk_overlap=4
        )
        self.assertGreater(len(chunks), 1)
        for previous, current in zip(chunks, chunks[1:]):
            previous_end = previous.metadata["chunk_start_index"] + len(previous.page_content)
            self.assertLess(current.metadata["chunk_start_index"], previous_end)
            self.assertEqual(
                previous.page_content.split()[-4:],
                current.page_content.split()[:4],
            )

    def test_preserves_nepali_sentence_punctuation_and_paragraphs(self):
        text = "पहिलो वाक्य। दोस्रो वाक्य॥\n\nतेस्रो वाक्य? चौथो वाक्य!"
        chunks = chunk_documents(
            [make_page(1, text)], tokenizer=self.tokenizer, chunk_size=30, chunk_overlap=4
        )
        self.assertEqual("".join(chunk.page_content for chunk in chunks), text)
        self.assertEqual(len(chunks), 1)
        self.assertIn("।", chunks[0].page_content)
        self.assertIn("॥", chunks[0].page_content)
        self.assertIn("?", chunks[0].page_content)
        self.assertIn("!", chunks[0].page_content)
        self.assertIn("\n\n", chunks[0].page_content)

    def test_long_sentence_splits_only_at_word_boundaries(self):
        text = " ".join(
            f"क्षत्रियको कथा अत्यन्तै लामो छ {index}।" for index in range(12)
        )
        chunks = chunk_documents(
            [make_page(1, text)], tokenizer=self.tokenizer, chunk_size=8, chunk_overlap=2
        )
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertTrue(unicodedata.is_normalized("NFC", chunk.page_content))
            self.assertFalse(unicodedata.category(chunk.page_content[0]).startswith("M"))
            start = chunk.metadata["chunk_start_index"]
            self.assertTrue(start == 0 or text[start - 1].isspace())
            self.assertLessEqual(chunk.metadata["chunk_token_count"], 8)

    def test_single_oversized_word_is_rejected_without_splitting_unicode(self):
        text = "क्ष" * 5
        class OneCodepointTokenizer:
            def encode(self, value, *, add_special_tokens=True):
                count = len(value)
                return ([101] if add_special_tokens else []) + list(range(count)) + ([102] if add_special_tokens else [])

        with self.assertRaisesRegex(ValueError, "single whitespace-delimited word"):
            chunk_documents(
                [make_page(1, text)],
                tokenizer=OneCodepointTokenizer(),
                chunk_size=4,
                chunk_overlap=0,
            )

    def test_page_citations_and_all_source_metadata_are_preserved(self):
        page = make_page(3, " ".join(f"क्षत्रिय कथा {index}।" for index in range(20)))
        chunks = chunk_documents(
            [page], tokenizer=self.tokenizer, chunk_size=12, chunk_overlap=4
        )
        self.assertGreater(len(chunks), 1)
        for index, chunk in enumerate(chunks):
            self.assertEqual(chunk.metadata["source"], page.metadata["source"])
            self.assertEqual(chunk.metadata["source_filename"], page.metadata["source_filename"])
            self.assertEqual(chunk.metadata["page"], 3)
            self.assertEqual(chunk.metadata["printed_page"], "७")
            self.assertEqual(chunk.metadata["extraction_method"], "ocr")
            self.assertEqual(chunk.metadata["extraction_quality"], "ocr_needs_review")
            self.assertTrue(chunk.metadata["review_required"])
            self.assertEqual(chunk.metadata["quality_flags"], ["control_character"])
            self.assertEqual(chunk.metadata["ocr_language"], "nep+eng")
            self.assertEqual(chunk.metadata["chunk_index"], index)
            self.assertEqual(chunk.metadata["page_chunk_index"], index)
            self.assertIn("chunk_token_count", chunk.metadata)
            self.assertTrue(any("\u0900" <= char <= "\u097f" for char in chunk.page_content))

    def test_chunks_do_not_combine_different_physical_pages(self):
        pages = [make_page(1, "पहिलो पृष्ठ। " * 8), make_page(2, "दोस्रो पृष्ठ। " * 8)]
        chunks = chunk_documents(
            pages, tokenizer=self.tokenizer, chunk_size=8, chunk_overlap=2
        )
        self.assertEqual({chunk.metadata["page"] for chunk in chunks}, {1, 2})
        self.assertEqual([chunk.metadata["chunk_index"] for chunk in chunks], list(range(len(chunks))))
        for page in (1, 2):
            page_chunks = [chunk for chunk in chunks if chunk.metadata["page"] == page]
            self.assertEqual(
                [chunk.metadata["page_chunk_index"] for chunk in page_chunks],
                list(range(len(page_chunks))),
            )
            self.assertTrue(all(chunk.metadata["source"] == "/books/example.pdf" for chunk in page_chunks))

    def test_empty_short_and_repeated_text_do_not_create_empty_or_duplicate_chunks(self):
        documents = [make_page(1, ""), make_page(2, "छोटो पाठ।")]
        chunks = chunk_documents(
            documents, tokenizer=self.tokenizer, chunk_size=10, chunk_overlap=2
        )
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].page_content, "छोटो पाठ।")
        self.assertEqual(chunks[0].metadata["page"], 2)
        self.assertTrue(all(chunk.page_content.strip() for chunk in chunks))
        repeated = chunk_documents(
            [make_page(4, "शब्द0 शब्द1 शब्द2 शब्द3 शब्द4")],
            tokenizer=self.tokenizer,
            chunk_size=6,
            chunk_overlap=2,
        )
        self.assertGreater(len(repeated), 1)
        self.assertTrue(all(a.page_content != b.page_content for a, b in zip(repeated, repeated[1:])))

        non_adjacent = chunk_documents(
            [make_page(6, "अदालत आदेश। अर्को सन्दर्भ। अदालत आदेश।")],
            tokenizer=self.tokenizer,
            chunk_size=4,
            chunk_overlap=0,
        )
        self.assertEqual(len(non_adjacent), 2)
        self.assertEqual(len({chunk.page_content for chunk in non_adjacent}), 2)

    def test_chunk_order_is_deterministic(self):
        documents = [make_page(1, " ".join(f"शब्द{n}" for n in range(25)))]
        first = chunk_documents(
            documents, tokenizer=self.tokenizer, chunk_size=10, chunk_overlap=3
        )
        second = chunk_documents(
            documents, tokenizer=self.tokenizer, chunk_size=10, chunk_overlap=3
        )
        self.assertEqual([chunk.page_content for chunk in first], [chunk.page_content for chunk in second])
        self.assertEqual([chunk.metadata for chunk in first], [chunk.metadata for chunk in second])

    def test_config_rejects_invalid_token_budget_and_overlap(self):
        for size, overlap in ((0, 0), (MAX_CHUNK_SIZE + 1, 0), (10, -1), (10, 10)):
            with self.subTest(size=size, overlap=overlap):
                with self.assertRaises(ValueError):
                    ChunkingConfig(size, overlap)

    def test_default_chunk_configuration_can_be_set_through_environment(self):
        with patch.dict(
            "os.environ",
            {"NEPRAG_CHUNK_SIZE": "200", "NEPRAG_CHUNK_OVERLAP": "32"},
        ):
            self.assertEqual(ChunkingConfig.from_env(), ChunkingConfig(200, 32))
        with patch.dict("os.environ", {"NEPRAG_CHUNK_SIZE": "not-a-number"}):
            with self.assertRaisesRegex(ValueError, "NEPRAG_CHUNK_SIZE"):
                ChunkingConfig.from_env()


class RealPdfChunkingTests(unittest.TestCase):
    def test_preprocessed_pages_from_initial_three_books_are_chunked(self):
        for filename in PDF_FILES:
            with self.subTest(pdf=filename):
                path = RAW_PDFS / filename
                if not path.exists():
                    self.skipTest(f"Local source PDF is absent: {path}")

                pages = preprocess_documents(load_pdf(path))
                self.assertEqual(len(pages), PAGE_COUNTS[filename])
                chunks = chunk_documents(pages, tokenizer=FakeNepaliTokenizer())
                nonempty_pages = {
                    page.metadata["page"] for page in pages if page.page_content.strip()
                }
                chunked_pages = {chunk.metadata["page"] for chunk in chunks}
                self.assertEqual(chunked_pages, nonempty_pages)
                self.assertEqual(
                    [chunk.metadata["chunk_index"] for chunk in chunks],
                    list(range(len(chunks))),
                )
                self.assertTrue(
                    all(chunk.metadata["chunk_token_count"] <= DEFAULT_CHUNK_SIZE for chunk in chunks)
                )
                for chunk in chunks:
                    self.assertIsInstance(chunk, Document)
                    self.assertEqual(chunk.metadata["source"], str(path.resolve()))
                    self.assertEqual(chunk.metadata["source_filename"], filename)
                    self.assertIn(chunk.metadata["page"], range(1, PAGE_COUNTS[filename] + 1))
                    self.assertIn("printed_page", chunk.metadata)
                    self.assertIn("extraction_method", chunk.metadata)
                    self.assertIn("extraction_quality", chunk.metadata)
                    self.assertIn("review_required", chunk.metadata)
                    self.assertIn("quality_flags", chunk.metadata)
                    self.assertTrue(unicodedata.is_normalized("NFC", chunk.page_content))
                    self.assertLessEqual(chunk.metadata["page_chunk_index"], len(chunks))


if __name__ == "__main__":
    unittest.main()
