import unittest
from pathlib import Path

from scripts.evaluate_retrieval import load_dataset, metrics_from_ranks


class RetrievalEvaluationMetricsTests(unittest.TestCase):
    def test_recall_and_mrr_use_answerable_query_ranks(self):
        metrics = metrics_from_ranks([1, 2, 6, None])
        self.assertEqual(metrics["questions"], 4)
        self.assertEqual(metrics["recall_at_1"], 0.25)
        self.assertEqual(metrics["recall_at_3"], 0.5)
        self.assertEqual(metrics["recall_at_5"], 0.5)
        self.assertAlmostEqual(metrics["mrr"], (1 + 0.5 + (1 / 6)) / 4)

    def test_empty_rank_list_has_zero_metrics(self):
        metrics = metrics_from_ranks([])
        self.assertEqual(metrics["questions"], 0)
        self.assertEqual(metrics["mrr"], 0.0)

    def test_expanded_dataset_has_verified_evidence_fields_and_expected_size(self):
        path = Path(__file__).resolve().parents[1] / "evals" / "retrieval_quality_expanded.jsonl"
        items = load_dataset(path)
        self.assertEqual(len(items), 30)
        self.assertEqual(sum(item["answerable"] for item in items), 24)
        self.assertEqual(sum(not item["answerable"] for item in items), 6)
        self.assertEqual(len({item["id"] for item in items}), 30)
        for item in items:
            if item["answerable"]:
                self.assertTrue(item["expected_evidence"])
                for evidence in item["expected_evidence"]:
                    self.assertTrue(evidence["source_filename"])
                    self.assertGreater(evidence["physical_page"], 0)
                    self.assertIn("evidence", evidence)
        multi_section = next(item for item in items if item["category"] == "multi-section")
        self.assertEqual(len(multi_section["expected_evidence"]), 2)


if __name__ == "__main__":
    unittest.main()
