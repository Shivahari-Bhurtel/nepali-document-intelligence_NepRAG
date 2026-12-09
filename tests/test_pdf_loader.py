"""Checks for the page-aware NepRAG PDF loader."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf
from langchain_core.documents import Document

from neprag.pdf_loader import (
    _analyze_native_text,
    _check_tesseract,
    _document_layer_is_suspicious,
    _last_numeric_line,
    load_pdf,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PDFS = PROJECT_ROOT / "data" / "raw"
EXPECTED_PAGES = {
    "champa_print.pdf": 56,
    "LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf": 378,
    "sahityaras-aananda-sataka.pdf": 24,
    "sahityaras-prithviraj-chauhan.pdf": 231,
}
EXPECTED_METHOD_COUNTS = {
    "champa_print.pdf": {"ocr": 55, "none": 1},
    "LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf": {"ocr": 376, "none": 2},
    "sahityaras-aananda-sataka.pdf": {"ocr": 24},
    "sahityaras-prithviraj-chauhan.pdf": {"ocr": 231},
}
EXPECTED_FOLIOS = {
    "champa_print.pdf": (6, "१"),
    "LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf": (6, "१"),
    "sahityaras-aananda-sataka.pdf": (1, "७"),
    "sahityaras-prithviraj-chauhan.pdf": (1, "१८"),
}


class LoaderHelperTests(unittest.TestCase):
    def test_detects_corrupt_unicode(self):
        flags = _analyze_native_text("क\ufffd\ue000\x01").flags
        self.assertEqual(flags, ["replacement_character", "private_use_character", "control_character"])

    def test_keeps_normal_whitespace(self):
        self.assertEqual(_analyze_native_text("नेपाली\nपाठ\tठीक छ").flags, [])

    def test_reads_only_a_standalone_numeric_tail_as_a_candidate(self):
        self.assertEqual(_last_numeric_line("पाठ यहाँ छ\n१२"), "१२")
        self.assertIsNone(_last_numeric_line("अन्तिम पद १२"))

    def test_flags_legacy_glyphs_without_a_control_character(self):
        quality = _analyze_native_text("पृ¾वीराज")
        self.assertIn("mixed_script_or_embedded_symbol", quality.flags)
        self.assertEqual(quality.suspicious_words, 1)

    def test_isolated_mixed_word_does_not_reclassify_a_whole_document(self):
        from neprag.pdf_loader import _DocumentProfile

        profile = _DocumentProfile(
            text_pages=1,
            pages_with_suspicious_words=1,
            suspicious_words=1,
            words=80,
        )
        self.assertFalse(_document_layer_is_suspicious(profile))

    def test_repeated_corruption_signals_reclassify_a_document(self):
        from neprag.pdf_loader import _DocumentProfile

        profile = _DocumentProfile(
            text_pages=24,
            hard_issue_pages=24,
            hard_issue_count=221,
        )
        self.assertTrue(_document_layer_is_suspicious(profile))

    def test_blank_page_has_no_visual_content(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "blank.pdf"
            document = pymupdf.open()
            document.new_page()
            document.save(path)
            document.close()

            loaded = load_pdf(path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].page_content, "")
            self.assertEqual(loaded[0].metadata["extraction_method"], "none")
            self.assertFalse(loaded[0].metadata["review_required"])

    def test_rejects_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_pdf(RAW_PDFS / "does-not-exist.pdf")

    def test_reports_missing_tesseract(self):
        with patch("neprag.pdf_loader.shutil.which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "Tesseract was not found"):
                _check_tesseract("nep+eng")

    def test_reports_missing_language_data(self):
        result = type(
            "Result",
            (),
            {"returncode": 0, "stdout": "List of available languages (1):\neng\n", "stderr": ""},
        )()
        with (
            patch("neprag.pdf_loader.shutil.which", return_value="/usr/bin/tesseract"),
            patch("neprag.pdf_loader.subprocess.run", return_value=result),
        ):
            with self.assertRaisesRegex(RuntimeError, "nep"):
                _check_tesseract("nep+eng")

    def test_clean_native_page_does_not_start_ocr(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "native.pdf"
            pdf = pymupdf.open()
            page = pdf.new_page()
            page.insert_text((72, 72), "A clean text page")
            pdf.save(path)
            pdf.close()

            with patch("neprag.pdf_loader._check_tesseract") as check_tesseract:
                document = load_pdf(path)[0]

            check_tesseract.assert_not_called()
            self.assertEqual(document.page_content, "A clean text page")
            self.assertEqual(document.metadata["extraction_method"], "native")
            self.assertEqual(document.metadata["page"], 1)
            self.assertFalse(document.metadata["review_required"])

    def test_reuses_native_text_from_quality_scan(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "native-pages.pdf"
            pdf = pymupdf.open()
            for page_number in range(3):
                page = pdf.new_page()
                page.insert_text((72, 72), f"Native page {page_number + 1}")
            pdf.save(path)
            pdf.close()

            from neprag import pdf_loader

            original_read = pdf_loader._read_native_text
            with patch(
                "neprag.pdf_loader._read_native_text", wraps=original_read
            ) as read_native_text:
                documents = load_pdf(path)

            self.assertEqual(read_native_text.call_count, len(documents))
            self.assertEqual(
                [document.page_content for document in documents],
                ["Native page 1", "Native page 2", "Native page 3"],
            )
            self.assertEqual(
                [document.metadata["page"] for document in documents], [1, 2, 3]
            )

    def test_ocr_page_records_folio_and_review_flag(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "drawn-page.pdf"
            pdf = pymupdf.open()
            page = pdf.new_page()
            page.draw_rect((40, 40, 150, 100))
            pdf.save(path)
            pdf.close()

            with (
                patch("neprag.pdf_loader._check_tesseract", return_value="tesseract"),
                patch("neprag.pdf_loader._ocr_page", return_value="नेपाली पाठ\n१२"),
                patch("neprag.pdf_loader._confirm_ocr_folio", return_value="१२"),
            ):
                timings = []
                document = load_pdf(
                    path,
                    timing_callback=lambda stage, duration: timings.append((stage, duration)),
                )[0]

            self.assertEqual(document.page_content, "नेपाली पाठ\n१२")
            self.assertEqual(document.metadata["page"], 1)
            self.assertEqual(document.metadata["printed_page"], "१२")
            self.assertEqual(document.metadata["printed_page_confidence"], "corroborated")
            self.assertEqual(document.metadata["extraction_method"], "ocr")
            self.assertEqual(document.metadata["extraction_quality"], "ocr_needs_review")
            self.assertTrue(document.metadata["review_required"])
            timing_fields = dict(timings)
            self.assertIn("native_text_profile_seconds", timing_fields)
            self.assertIn("page_document_build_seconds", timing_fields)
            self.assertGreaterEqual(timing_fields["ocr_seconds"], 0)

    def test_ocr_failure_is_reported(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "ocr-failure.pdf"
            pdf = pymupdf.open()
            pdf.new_page().draw_rect((40, 40, 150, 100))
            pdf.save(path)
            pdf.close()

            with (
                patch("neprag.pdf_loader._check_tesseract", return_value="tesseract"),
                patch("neprag.pdf_loader._ocr_page", side_effect=RuntimeError("OCR failed")),
            ):
                document = load_pdf(path)[0]

            self.assertEqual(document.page_content, "")
            self.assertEqual(document.metadata["extraction_method"], "none")
            self.assertEqual(document.metadata["extraction_quality"], "failed")
            self.assertTrue(document.metadata["review_required"])
            self.assertIn("OCR failed", document.metadata["extraction_error"])


class RealPdfIntegrationTests(unittest.TestCase):
    def test_all_four_pdfs_keep_physical_page_metadata(self):
        for filename, expected_count in EXPECTED_PAGES.items():
            with self.subTest(pdf=filename):
                path = RAW_PDFS / filename
                if not path.exists():
                    self.skipTest(f"Local source PDF is absent: {path}")

                documents = load_pdf(path)
                self.assertEqual(len(documents), expected_count)
                methods = {}
                for item in documents:
                    method = item.metadata["extraction_method"]
                    methods[method] = methods.get(method, 0) + 1
                self.assertEqual(methods, EXPECTED_METHOD_COUNTS[filename])
                self.assertTrue(all(isinstance(item, Document) for item in documents))
                self.assertEqual(
                    [item.metadata["page"] for item in documents],
                    list(range(1, expected_count + 1)),
                )
                for item in documents:
                    self.assertEqual(item.metadata["source"], str(path.resolve()))
                    self.assertEqual(item.metadata["source_filename"], filename)
                    self.assertIn("printed_page", item.metadata)
                    self.assertIn("printed_page_confidence", item.metadata)
                    self.assertIn("extraction_method", item.metadata)
                    self.assertIn("extraction_quality", item.metadata)
                    self.assertIn("review_required", item.metadata)

                # Every non-empty OCR result is explicitly left for human review.
                for item in documents:
                    if item.metadata["extraction_method"] == "ocr" and item.page_content:
                        self.assertTrue(item.metadata["review_required"])

                folio_page, expected_folio = EXPECTED_FOLIOS[filename]
                self.assertEqual(
                    documents[folio_page - 1].metadata["printed_page"],
                    expected_folio,
                )
                self.assertEqual(
                    documents[folio_page - 1].metadata["printed_page_confidence"],
                    "corroborated",
                )

                sample = documents[5 if expected_count > 5 else 0]
                if sample.page_content:
                    self.assertEqual(sample.metadata["extraction_method"], "ocr")
                    self.assertTrue(any("\u0900" <= char <= "\u097f" for char in sample.page_content))


if __name__ == "__main__":
    unittest.main()
