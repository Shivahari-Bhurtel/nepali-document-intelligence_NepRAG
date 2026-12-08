"""Tests for conservative Nepali text preprocessing."""

import unicodedata
import unittest
from pathlib import Path

from langchain_core.documents import Document

from neprag.pdf_loader import load_pdf
from neprag.text_preprocessing import preprocess_documents, preprocess_text


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PDFS = PROJECT_ROOT / "data" / "raw"
PDF_FILES = (
    "champa_print.pdf",
    "LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf",
    "sahityaras-aananda-sataka.pdf",
    "sahityaras-prithviraj-chauhan.pdf",
)


class PreprocessTextTests(unittest.TestCase):
    def test_preserves_nepali_letters_matras_conjuncts_and_joiners(self):
        text = "क्षत्रिय, विद्यालय, क्\u200dष"
        self.assertEqual(preprocess_text(text), text)

    def test_normalizes_unicode_to_nfc(self):
        decomposed = "क\u093c"
        normalized = preprocess_text(decomposed)
        self.assertEqual(normalized, unicodedata.normalize("NFC", decomposed))
        self.assertTrue(unicodedata.is_normalized("NFC", normalized))

    def test_collapses_repeated_spaces_and_unicode_space_separators(self):
        self.assertEqual(preprocess_text("नेपाली   पाठ\u00a0\u00a0ठीक"), "नेपाली पाठ ठीक")

    def test_preserves_paragraph_boundaries_and_limits_excess_blank_lines(self):
        self.assertEqual(
            preprocess_text("पहिलो अनुच्छेद।\n\n\n\nदोस्रो अनुच्छेद।"),
            "पहिलो अनुच्छेद।\n\nदोस्रो अनुच्छेद।",
        )

    def test_preserves_meaningful_punctuation_and_technical_terms(self):
        text = "प्रश्न? उत्तर: RAG, BM25, API v1.2; अनि (उदाहरण)!"
        self.assertEqual(preprocess_text(text), text)

    def test_removes_nonprinting_control_noise_without_deleting_visible_symbols(self):
        self.assertEqual(preprocess_text("शब्द\x01\x7fपाठ — पृ¾वी"), "शब्द पाठ — पृ¾वी")

    def test_empty_document_text(self):
        self.assertEqual(preprocess_text("\n \t \n"), "")

    def test_already_clean_text_is_unchanged(self):
        text = "नेपालको साहित्य।\n\nदोस्रो अनुच्छेदमा RAG छ।"
        self.assertEqual(preprocess_text(text), text)

    def test_preprocessing_is_idempotent(self):
        text = "  क्ष\u093f  पाठ\x02!\n\n\nअर्को   अनुच्छेद?  "
        once = preprocess_text(text)
        self.assertEqual(preprocess_text(once), once)

    def test_preprocesses_into_new_documents_and_copies_metadata(self):
        metadata = {
            "source": "/books/test.pdf",
            "source_filename": "test.pdf",
            "page": 2,
            "printed_page": "१",
            "printed_page_confidence": "corroborated",
            "extraction_method": "ocr",
            "extraction_quality": "ocr_needs_review",
            "review_required": True,
            "quality_flags": ["control_character"],
            "ocr_language": "nep+eng",
            "other_field": {"value": 1},
        }
        original = Document(page_content="  नेपाली   पाठ\x01।  ", metadata=metadata)
        output = preprocess_documents([original])

        self.assertEqual(len(output), 1)
        self.assertIsNot(output[0], original)
        self.assertEqual(output[0].page_content, "नेपाली पाठ ।")
        self.assertEqual(output[0].metadata, metadata)
        self.assertIsNot(output[0].metadata, original.metadata)
        self.assertEqual(original.page_content, "  नेपाली   पाठ\x01।  ")
        output[0].metadata["other_field"]["value"] = 2
        self.assertEqual(original.metadata["other_field"]["value"], 1)

    def test_empty_document_and_input_order_are_preserved(self):
        documents = [
            Document(page_content="", metadata={"page": 1}),
            Document(page_content="  ठीक   छ ", metadata={"page": 2}),
        ]
        result = preprocess_documents(documents)
        self.assertEqual([item.page_content for item in result], ["", "ठीक छ"])
        self.assertEqual([item.metadata["page"] for item in result], [1, 2])


class RealPdfPreprocessingTests(unittest.TestCase):
    def test_all_four_loader_outputs_are_preprocessed_without_losing_metadata(self):
        for filename in PDF_FILES:
            with self.subTest(pdf=filename):
                path = RAW_PDFS / filename
                if not path.exists():
                    self.skipTest(f"Local test PDF is absent: {path}")

                original_documents = load_pdf(path)
                processed_documents = preprocess_documents(original_documents)
                self.assertEqual(len(processed_documents), len(original_documents))
                self.assertEqual(
                    [document.metadata["page"] for document in processed_documents],
                    [document.metadata["page"] for document in original_documents],
                )
                for original, processed in zip(original_documents, processed_documents):
                    self.assertIsNot(processed, original)
                    self.assertEqual(processed.metadata, original.metadata)
                    self.assertTrue(unicodedata.is_normalized("NFC", processed.page_content))
                    self.assertEqual(
                        preprocess_text(processed.page_content), processed.page_content
                    )
                    self.assertEqual(
                        processed_documents[processed.metadata["page"] - 1].metadata["page"],
                        original.metadata["page"],
                    )


if __name__ == "__main__":
    unittest.main()
