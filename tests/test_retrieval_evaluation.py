import unittest
from pathlib import Path

from evals.scripts.evaluate_retrieval import load_dataset, metrics_from_ranks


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
        path = (
            Path(__file__).resolve().parents[1]
            / "evals"
            / "datasets"
            / "retrieval_questions_v2.jsonl"
        )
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


from neprag.retrieval_evaluation import (
    NepaliBM25,
    distribution_based_score_fusion,
    nepali_lexical_tokens,
    normalized_discounted_cumulative_gain,
    reciprocal_rank_fusion,
    validate_query_rewrite,
)
from neprag.sparse_retrieval import SparseRetrievalIndex


class NepaliLexicalRetrievalTests(unittest.TestCase):
    def test_tokens_preserve_nepali_marks_names_numbers_and_rare_terms(self) -> None:
        tokens = nepali_lexical_tokens("ऐना-अगाडि, लक्ष्मीप्रसाद २०२५।")
        self.assertEqual(tokens, ["ऐना", "अगाडि", "लक्ष्मीप्रसाद", "२०२५"])

    def test_nfc_and_decomposed_text_produce_the_same_tokens(self) -> None:
        self.assertEqual(
            nepali_lexical_tokens("é नेपाली"),
            nepali_lexical_tokens("e\u0301 नेपाली"),
        )

    def test_sparse_index_maps_hits_to_deterministic_point_ids_and_normalizes_ocr(self) -> None:
        index = SparseRetrievalIndex(
            ["p23", "p26"],
            ["एक मैहनापछि मदन पुगे ह्लासाको नजीक।", "छ मैहना भयो खसम हजूर!"],
        )
        hits = index.search("मदन हलासाको नजिक पुगेपछि कति महिना बित्यो", limit=2)
        self.assertIn("p23", {hit.point_id for hit in hits})
        self.assertEqual(nepali_lexical_tokens("मैहनापछि"), ["महिना"])
        self.assertEqual(nepali_lexical_tokens("महिनापछि"), ["महिना"])

    def test_sparse_search_does_not_match_only_generic_question_words(self) -> None:
        index = NepaliBM25(["चम्पाको कथामा पात्रहरूले घरपरिवारको विषयमा कुरा गरे।"])
        self.assertEqual(index.search("२०२४ ओलम्पिक कहाँ आयोजना भयो?"), [])

    def test_bm25_retrieves_rare_name_and_exact_number(self) -> None:
        index = NepaliBM25(
            [
                "सुब्बाबाजेले चम्पासँग कुरा गरे।",
                "दुष्यन्तले शकुन्तलालाई भेटे।",
                "चम्पाको उमेर २०२५ सालमा उल्लेख छ।",
            ]
        )
        result = index.search("सुब्बाबाजेले चम्पासँग", limit=2)
        self.assertEqual(result[0].index, 0)
        self.assertEqual(index.search("२०२५", limit=1)[0].index, 2)

    def test_rrf_uses_ranks_and_supports_weighted_rankings(self) -> None:
        fused = reciprocal_rank_fusion(
            [["dense-a", "shared", "dense-b"], ["shared", "lexical-a"]],
            rank_constant=1,
        )
        self.assertEqual(fused[0][0], "shared")
        weighted = reciprocal_rank_fusion(
            [["dense-a", "shared"], ["shared", "lexical-a"]],
            weights=[0.1, 0.9],
            rank_constant=1,
        )
        self.assertEqual(weighted[0][0], "shared")

    def test_distribution_fusion_normalizes_each_score_scale(self) -> None:
        fused = distribution_based_score_fusion(
            [
                [("dense", 0.8), ("shared", 0.7)],
                [("shared", 21.0), ("lexical", 10.0)],
            ]
        )
        self.assertEqual(fused[0][0], "shared")

    def test_ndcg_uses_graded_relevance(self) -> None:
        relevance = {"exact": 2, "page": 1}
        good = normalized_discounted_cumulative_gain(
            ["exact", "page"], relevance, cutoff=2
        )
        reversed_order = normalized_discounted_cumulative_gain(
            ["page", "exact"], relevance, cutoff=2
        )
        self.assertGreater(good, reversed_order)
        self.assertEqual(good, 1.0)

    def test_query_rewrite_validation_preserves_content_and_numbers(self) -> None:
        valid = validate_query_rewrite(
            "२०२५ मा मदन कहाँ गए?",
            "२०२५ सालमा मदन कुन ठाउँमा पुगे?",
        )
        self.assertTrue(valid["accepted"])
        self.assertTrue(valid["numbers_preserved"])

        changed_number = validate_query_rewrite(
            "२०२५ मा मदन कहाँ गए?",
            "२०२४ सालमा मदन कुन ठाउँमा पुगे?",
        )
        self.assertFalse(changed_number["accepted"])
        self.assertEqual(changed_number["rejection_reason"], "number_or_date_changed")

    def test_query_rewrite_validation_rejects_answer_leak_and_drift(self) -> None:
        leaked = validate_query_rewrite(
            "चम्पाले फिल्मका गाना कहाँ गुनगुनाउँथिन्?",
            "चम्पाले ऐनाअगाडि फिल्मका गाना कहाँ गुनगुनाउँथिन्?",
            expected_answer="ऐनाअगाडि",
        )
        self.assertEqual(leaked["rejection_reason"], "expected_answer_leak")
        drifted = validate_query_rewrite("सुब्बाबाजे कहाँ गए?", "यसको उत्तर ऐनामा छ।")
        self.assertEqual(drifted["rejection_reason"], "low_content_term_overlap")


if __name__ == "__main__":
    unittest.main()
