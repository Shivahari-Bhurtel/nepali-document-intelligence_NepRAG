"""The user-facing corpus is limited to the three approved source PDFs."""

from __future__ import annotations

import unittest
from pathlib import Path

from neprag.corpus import SUPPORTED_BOOK_DOCUMENT_IDS, SUPPORTED_BOOK_FILENAMES
from neprag.qdrant_store import document_identity


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"


class SupportedCorpusTests(unittest.TestCase):
    def test_only_the_three_approved_books_are_in_the_application_corpus(self):
        self.assertEqual(
            SUPPORTED_BOOK_FILENAMES,
            {
                "munamadan.pdf",
                "champa_print.pdf",
                "LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf",
            },
        )
        self.assertEqual(len(SUPPORTED_BOOK_DOCUMENT_IDS), 3)

    def test_raw_sources_match_the_approved_content_identities(self):
        raw_pdfs = {path.name: path for path in RAW_DIR.glob("*.pdf")}
        self.assertEqual(set(raw_pdfs), set(SUPPORTED_BOOK_FILENAMES))
        self.assertEqual(
            {document_identity(path) for path in raw_pdfs.values()},
            SUPPORTED_BOOK_DOCUMENT_IDS,
        )


if __name__ == "__main__":
    unittest.main()
