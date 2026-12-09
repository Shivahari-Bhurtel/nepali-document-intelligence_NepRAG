from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from evals.scripts.validate_dataset import validate_file, validate_records


def answerable_v3(question_id: str = "q-1", question: str = "चम्पा कहाँ गइन्?") -> dict:
    return {
        "schema_version": 3,
        "id": question_id,
        "category": "direct-factual",
        "question": question,
        "answerability": "answerable",
        "answerable": True,
        "expected_behavior": "answer",
        "expected_answer": "घरमा।",
        "expected_evidence": [
            {
                "source_filename": "champa_print.pdf",
                "physical_page": 10,
                "chunk_index": 18,
                "evidence": "चम्पा घरमा गइन्।",
                "verification": "source_visual",
                "verification_rationale": "Original page 10 visibly states the event.",
            }
        ],
    }


class DatasetValidatorTests(unittest.TestCase):
    def test_valid_v2_remains_compatible_with_missing_v3_fields_as_warnings(self) -> None:
        record = {
            "id": "legacy-1",
            "category": "direct-factual",
            "question": "चम्पा कहाँ गइन्?",
            "answerable": True,
            "expected_answer": "घरमा।",
            "expected_evidence": [
                {
                    "source_filename": "champa_print.pdf",
                    "physical_page": 10,
                    "chunk_index": 18,
                    "evidence": "चम्पा घरमा गइन्।",
                }
            ],
        }
        report = validate_records([record], page_counts={"champa_print.pdf": 56})
        self.assertTrue(report.valid, report.errors)
        self.assertTrue(any("v2" in warning.message for warning in report.warnings))

    def test_valid_v3_answerable_and_unanswerable_records(self) -> None:
        canonical = answerable_v3("q-canonical")
        canonical["question_class"] = canonical.pop("answerability")
        negative = {
            "schema_version": 3,
            "id": "q-2",
            "category": "unanswerable",
            "question": "चम्पाले कुन विश्वविद्यालयबाट स्नातक गरिन्?",
            "question_class": "unanswerable",
            "answerable": False,
            "expected_behavior": "abstain",
            "expected_answer": None,
            "answerability_reason": "The four works contain no university or graduation record for Champa.",
            "expected_evidence": [],
        }
        report = validate_records(
            [canonical, negative],
            page_counts={"champa_print.pdf": 56},
        )
        self.assertTrue(report.valid, report.errors)

    def test_hard_errors_cover_ids_labels_sources_pages_reasons_and_evidence(self) -> None:
        first = answerable_v3()
        second = answerable_v3()
        second["expected_evidence"][0]["source_filename"] = "unknown.pdf"
        second["expected_evidence"][0]["physical_page"] = 0
        second["answerability"] = "ambiguous"
        second["answerable"] = True
        second["expected_behavior"] = "answer"
        second["answerability_reason"] = ""
        third = answerable_v3("q-3", " ")
        report = validate_records([first, second, third])
        messages = "\n".join(issue.message for issue in report.errors)
        self.assertFalse(report.valid)
        for expected in (
            "duplicate id",
            "duplicate normalized question",
            "non-empty string",
            "source_filename",
            "positive integer",
            "conflicts with answerability",
        ):
            self.assertIn(expected, messages)

    def test_near_duplicate_and_shared_evidence_are_warnings(self) -> None:
        first = answerable_v3()
        second = answerable_v3("q-2", "चम्पा कहाँ गइन्")
        report = validate_records([first, second])
        self.assertTrue(report.valid, report.errors)
        self.assertTrue(any("near-duplicate" in item.message for item in report.warnings))
        self.assertTrue(any("evidence reused" in item.message for item in report.warnings))

    def test_multi_page_category_requires_two_distinct_pages(self) -> None:
        record = answerable_v3()
        record["category"] = "multi-page"
        report = validate_records([record])
        self.assertTrue(any("at least two physical pages" in issue.message for issue in report.errors))

    def test_invalid_jsonl_is_reported_and_input_is_never_modified(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.jsonl"
            original = '{"id":"ok"}\n{not-json}\n'
            path.write_text(original, encoding="utf-8")
            report = validate_file(path)
            self.assertFalse(report.valid)
            self.assertTrue(any("invalid JSON" in item.message for item in report.errors))
            self.assertEqual(path.read_text(encoding="utf-8"), original)

    def test_v3_requires_visual_verification_rationale(self) -> None:
        record = answerable_v3()
        record["expected_evidence"][0]["verification"] = "ocr_only"
        record["expected_evidence"][0].pop("verification_rationale")
        report = validate_records([record])
        messages = "\n".join(issue.message for issue in report.errors)
        self.assertIn("verification_rationale", messages)
        self.assertIn("source_visual", messages)


if __name__ == "__main__":
    unittest.main()
