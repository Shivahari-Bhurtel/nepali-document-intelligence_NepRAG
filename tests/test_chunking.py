"""Tests for page-isolated LangChain text chunking."""

import unicodedata
import unittest
from pathlib import Path

from langchain_core.documents import Document

from neprag.chunking import ChunkingConfig, chunk_documents
from neprag.pdf_loader import load_pdf
from neprag.text_preprocessing import preprocess_documents


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PDFS = PROJECT_ROOT / "data" / "raw"
PDF_FILES = (
    "champa_print.pdf",
    "LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf",
    "sahityaras-aananda-sataka.pdf",
    "sahityaras-prithviraj-chauhan.pdf",
)
PAGE_COUNTS = {
    "champa_print.pdf": 56,
    "LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf": 378,
    "sahityaras-aananda-sataka.pdf": 24,
    "sahityaras-prithviraj-chauhan.pdf": 231,
}


def make_page(page: int, text: str, **metadata) -> Document:
    return Document(
        page_content=text,
        metadata={
            "source": "/books/example.pdf",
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
    def test_chunk_size_and_overlap_are_configurable(self):
        text = " ".join(f"शब्द{index}" for index in range(40))
        chunks = chunk_documents(
            [make_page(1, text)], chunk_size=48, chunk_overlap=12
        )
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.page_content) <= 48 for chunk in chunks))
        self.assertTrue(all(chunk.metadata["chunk_size"] == 48 for chunk in chunks))
        self.assertTrue(all(chunk.metadata["chunk_overlap"] == 12 for chunk in chunks))

    def test_overlap_repeats_text_between_adjacent_chunks(self):
        text = " ".join(f"शब्द{index}" for index in range(30))
        chunks = chunk_documents([make_page(1, text)], chunk_size=50, chunk_overlap=15)
        self.assertGreater(len(chunks), 1)
        for previous, current in zip(chunks, chunks[1:]):
            previous_end = previous.metadata["chunk_start_index"] + len(previous.page_content)
            self.assertLess(current.metadata["chunk_start_index"], previous_end)
            self.assertTrue(
                set(previous.page_content.split()[-2:])
                & set(current.page_content.split()[:2])
            )

    def test_page_citations_and_all_metadata_are_preserved(self):
        page = make_page(3, "क्षत्रिय कथा। " * 20)
        chunks = chunk_documents([page], chunk_size=40, chunk_overlap=8)
        self.assertGreater(len(chunks), 1)
        for index, chunk in enumerate(chunks):
            self.assertEqual(chunk.metadata["source"], page.metadata["source"])
            self.assertEqual(chunk.metadata["page"], 3)
            self.assertEqual(chunk.metadata["printed_page"], "७")
            self.assertEqual(chunk.metadata["extraction_method"], "ocr")
            self.assertEqual(chunk.metadata["extraction_quality"], "ocr_needs_review")
            self.assertTrue(chunk.metadata["review_required"])
            self.assertEqual(chunk.metadata["quality_flags"], ["control_character"])
            self.assertEqual(chunk.metadata["ocr_language"], "nep+eng")
            self.assertEqual(chunk.metadata["chunk_index"], index)
            self.assertEqual(chunk.metadata["page_chunk_index"], index)
            self.assertTrue(any("\u0900" <= char <= "\u097f" for char in chunk.page_content))

    def test_chunks_do_not_combine_different_physical_pages(self):
        pages = [make_page(1, "पहिलो पृष्ठ। " * 8), make_page(2, "दोस्रो पृष्ठ। " * 8)]
        chunks = chunk_documents(pages, chunk_size=30, chunk_overlap=5)
        self.assertEqual({chunk.metadata["page"] for chunk in chunks}, {1, 2})
        self.assertEqual([chunk.metadata["chunk_index"] for chunk in chunks], list(range(len(chunks))))
        for page in (1, 2):
            page_chunks = [chunk for chunk in chunks if chunk.metadata["page"] == page]
            self.assertEqual(
                [chunk.metadata["page_chunk_index"] for chunk in page_chunks],
                list(range(len(page_chunks))),
            )
            self.assertTrue(all(chunk.metadata["source"] == "/books/example.pdf" for chunk in page_chunks))

    def test_empty_and_short_documents(self):
        documents = [make_page(1, ""), make_page(2, "छोटो पाठ।")]
        chunks = chunk_documents(documents, chunk_size=100, chunk_overlap=10)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].page_content, "छोटो पाठ।")
        self.assertEqual(chunks[0].metadata["page"], 2)

    def test_chunk_order_is_deterministic(self):
        documents = [make_page(1, " ".join(f"शब्द{n}" for n in range(25)))]
        first = chunk_documents(documents, chunk_size=40, chunk_overlap=10)
        second = chunk_documents(documents, chunk_size=40, chunk_overlap=10)
        self.assertEqual([chunk.page_content for chunk in first], [chunk.page_content for chunk in second])
        self.assertEqual([chunk.metadata for chunk in first], [chunk.metadata for chunk in second])

    def test_config_rejects_invalid_size_and_overlap(self):
        for size, overlap in ((0, 0), (10, -1), (10, 10)):
            with self.subTest(size=size, overlap=overlap):
                with self.assertRaises(ValueError):
                    ChunkingConfig(size, overlap)


class RealPdfChunkingTests(unittest.TestCase):
    def test_preprocessed_pages_from_all_four_pdfs_are_chunked(self):
        for filename in PDF_FILES:
            with self.subTest(pdf=filename):
                path = RAW_PDFS / filename
                if not path.exists():
                    self.skipTest(f"Local test PDF is absent: {path}")

                pages = preprocess_documents(load_pdf(path))
                self.assertEqual(len(pages), PAGE_COUNTS[filename])
                chunks = chunk_documents(pages)
                nonempty_pages = {
                    page.metadata["page"] for page in pages if page.page_content.strip()
                }
                chunked_pages = {chunk.metadata["page"] for chunk in chunks}
                self.assertEqual(chunked_pages, nonempty_pages)
                self.assertEqual(
                    [chunk.metadata["chunk_index"] for chunk in chunks],
                    list(range(len(chunks))),
                )
                self.assertTrue(all(len(chunk.page_content) <= 800 for chunk in chunks))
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
