from __future__ import annotations

import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path


DATASET = Path(__file__).resolve().parents[1] / "evals/datasets/retrieval_phase2.jsonl"
ALLOWED = {
    "champa_print.pdf",
    "LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf",
    "munamadan.pdf",
}
DOCUMENT_IDS = {
    "champa_print.pdf": "0238ea545ea0a1d31d121fb7d6ab0a4b75186432200b854890cf734aa3a4ba32",
    "LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf": "e10d8c7667ca64706a2708cbd7820101771181c0c39becdaeda1d7cba1f39e1d",
    "munamadan.pdf": "be284cf1cbf67cbea643e3c869ef6d577be2229cb88f1d571ea54bc4e2647393",
}


class RetrievalPhase2DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_dataset_reuses_reviewed_labels_and_has_unique_ids(self) -> None:
        self.assertEqual(len(self.rows), 73)
        self.assertEqual(len({row["id"] for row in self.rows}), len(self.rows))
        self.assertEqual(
            Counter(row["question_class"] for row in self.rows),
            {"answerable": 53, "unanswerable": 20},
        )

    def test_answerable_evidence_is_scoped_to_active_books(self) -> None:
        for row in self.rows:
            if row["question_class"] == "answerable":
                self.assertTrue(row["expected_evidence"])
                self.assertIn(row["difficulty"], {"easy", "medium", "hard"})
                self.assertTrue(all(item["source_filename"] in ALLOWED for item in row["expected_evidence"]))
                for item in row["expected_evidence"]:
                    self.assertEqual(item["document_id"], DOCUMENT_IDS[item["source_filename"]])
                    self.assertEqual(item["relevance_grade"], 2)
                    self.assertGreater(item["physical_page"], 0)
                self.assertIn(
                    row["label_source"],
                    {
                        "rag_benchmark_v3 source-visual review",
                        "original PDF page visually verified",
                        "original PDF pages visually verified",
                    },
                )

    def test_development_and_heldout_are_split_by_evidence_page(self) -> None:
        page_splits: dict[tuple[str, int], set[str]] = defaultdict(set)
        for row in self.rows:
            self.assertIn(row["split"], {"development", "heldout"})
            for evidence in row.get("expected_evidence", []):
                page_splits[(evidence["source_filename"], evidence["physical_page"])].add(row["split"])
        self.assertTrue(all(len(splits) == 1 for splits in page_splits.values()))
        for row in self.rows:
            if len(row.get("expected_evidence", [])) > 1:
                self.assertEqual(
                    len({
                        next(iter(page_splits[(item["source_filename"], item["physical_page"])]))
                        for item in row["expected_evidence"]
                    }),
                    1,
                )
        self.assertTrue(any(row["split"] == "development" for row in self.rows))
        self.assertTrue(any(row["split"] == "heldout" for row in self.rows))


if __name__ == "__main__":
    unittest.main()
