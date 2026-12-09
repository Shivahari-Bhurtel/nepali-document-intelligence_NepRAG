"""Tests for the read-only QA benchmark helpers."""

from __future__ import annotations

import unittest
from pathlib import Path

from evals.scripts.run_qa_benchmark import (
    _load_dataset,
    _citations_match_sources,
    _percentile,
    _retrieval_hit,
)


_DATASET = Path(__file__).resolve().parents[1] / "evals" / "datasets" / "nepali_qa.jsonl"


class BenchmarkHelperTests(unittest.TestCase):
    def test_checked_in_dataset_has_reproducible_source_and_chunk_fields(self) -> None:
        items = _load_dataset(_DATASET)

        self.assertEqual(len(items), 2)
        self.assertTrue(all(item["source_filename"] for item in items))
        self.assertTrue(all(item["expected_page"] == 1 for item in items))
        self.assertTrue(all(item["expected_chunk_index"] == 0 for item in items))
        self.assertTrue(all(item["evidence"] for item in items))

    def test_retrieval_hit_requires_expected_page_and_chunk(self) -> None:
        references = [
            {"physical_page": 1, "chunk_index": 1},
            {"physical_page": 2, "chunk_index": 0},
        ]
        self.assertFalse(
            _retrieval_hit(references, expected_page=1, expected_chunk_index=0)
        )
        self.assertTrue(
            _retrieval_hit(references, expected_page=2, expected_chunk_index=0)
        )

    def test_percentile_uses_nearest_rank_for_small_samples(self) -> None:
        self.assertEqual(_percentile([4.0, 1.0, 3.0, 2.0], 0.50), 2.0)
        self.assertEqual(_percentile([4.0, 1.0, 3.0, 2.0], 0.95), 4.0)

    def test_citations_must_match_a_retrieved_reference_and_page(self) -> None:
        references = [
            {"reference_id": 1, "source": "/a.pdf", "physical_page": 4}
        ]
        self.assertTrue(_citations_match_sources(references, references))
        self.assertFalse(
            _citations_match_sources(
                [{"reference_id": 2, "source": "/a.pdf", "physical_page": 4}],
                references,
            )
        )
        self.assertFalse(
            _citations_match_sources(
                [{"reference_id": 1, "source": "/a.pdf", "physical_page": 99}],
                references,
            )
        )
        self.assertFalse(_citations_match_sources([], references))


if __name__ == "__main__":
    unittest.main()
