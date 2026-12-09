"""Semantic retrieval tests using an isolated local Qdrant collection."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from neprag.embedding import EMBEDDING_DIMENSION
from neprag.qdrant_store import QdrantConfig, insert_embedded_chunks, open_qdrant
from neprag.retrieval import (
    RetrievalResult,
    extract_page_number_hint,
    rerank_by_lexical_overlap,
    semantic_search,
    split_multi_part_query,
)


class FixedQueryEmbedding(Embeddings):
    def __init__(self, vector: list[float]):
        self.vector = vector
        self.queries: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise AssertionError("retrieval must not embed the stored corpus")

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return self.vector


class SemanticSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.pdf_a = root / "champa_print.pdf"
        self.pdf_b = root / "munamadan.pdf"
        self.pdf_a.write_bytes(b"book a")
        self.pdf_b.write_bytes(b"book b")
        self.config = QdrantConfig(storage_path=root / "qdrant", collection_name="retrieval_test")
        self.client = open_qdrant(self.config)
        self.model = FixedQueryEmbedding([1.0, 0.0, 0.0] + [0.0] * (EMBEDDING_DIMENSION - 3))

    def tearDown(self) -> None:
        self.client.close()
        self.temporary.cleanup()

    def _store_sample_chunks(self) -> None:
        chunks = [
            Document(
                page_content="दुष्यन्त र शकुन्तलाको भेट आश्रममा हुन्छ।",
                metadata={
                    "source": str(self.pdf_a),
                    "source_filename": self.pdf_a.name,
                    "page": 12,
                    "printed_page": "८",
                    "chunk_index": 30,
                    "extraction_method": "ocr",
                    "extraction_quality": "ocr_needs_review",
                    "review_required": True,
                    "quality_flags": ["ocr_used"],
                },
            ),
            Document(
                page_content="पृथ्वीराज चौहानको वीरताको वर्णन।",
                metadata={"source": str(self.pdf_a), "source_filename": self.pdf_a.name, "page": 21, "printed_page": "१७", "chunk_index": 52},
            ),
            Document(
                page_content="बिरुवाले प्रकाश संश्लेषणबाट खाना बनाउँछन्।",
                metadata={"source": str(self.pdf_b), "source_filename": self.pdf_b.name, "page": 2, "printed_page": None, "chunk_index": 4},
            ),
        ]
        vectors = [
            [1.0, 0.0, 0.0] + [0.0] * (EMBEDDING_DIMENSION - 3),
            [0.8, 0.6, 0.0] + [0.0] * (EMBEDDING_DIMENSION - 3),
            [-1.0, 0.0, 0.0] + [0.0] * (EMBEDDING_DIMENSION - 3),
        ]
        insert_embedded_chunks(
            self.client,
            chunks[:2],
            vectors[:2],
            self.pdf_a,
            config=self.config,
            document_id="0238ea545ea0a1d31d121fb7d6ab0a4b75186432200b854890cf734aa3a4ba32",
        )
        insert_embedded_chunks(
            self.client,
            [chunks[2]],
            [vectors[2]],
            self.pdf_b,
            config=self.config,
            document_id="be284cf1cbf67cbea643e3c869ef6d577be2229cb88f1d571ea54bc4e2647393",
        )

    def test_empty_collection_returns_no_results(self) -> None:
        results = semantic_search("शकुन्तला को हुन्?", self.client, self.model, config=self.config)
        self.assertEqual(results, [])
        self.assertEqual(self.model.queries, ["शकुन्तला को हुन्?"])

    def test_query_uses_same_conservative_preprocessing_as_indexed_text(self) -> None:
        query = "  e\u0301   नेपाली\t पाठ  "
        semantic_search(query, self.client, self.model, config=self.config)
        self.assertEqual(self.model.queries, ["é नेपाली पाठ"])

    def test_top_k_ranking_and_citations_are_preserved(self) -> None:
        self._store_sample_chunks()
        timings: dict[str, float] = {}
        results = semantic_search(
            "What happens when Dushyanta meets Shakuntala?",
            self.client,
            self.model,
            top_k=2,
            config=self.config,
            timings=timings,
        )
        self.assertEqual(len(results), 2)
        self.assertGreaterEqual(results[0].score, results[1].score)
        self.assertIn("दुष्यन्त", results[0].page_content)
        self.assertEqual(results[0].source, str(self.pdf_a))
        self.assertEqual(results[0].page, 12)
        self.assertEqual(results[0].printed_page, "८")
        self.assertEqual(results[0].chunk_index, 30)
        self.assertEqual(results[0].extraction_method, "ocr")
        self.assertEqual(results[0].review_required, True)
        self.assertEqual(results[0].quality_flags, ["ocr_used"])
        self.assertEqual(results[0].metadata["page"], 12)
        self.assertTrue(results[0].point_id)
        self.assertGreaterEqual(timings["query_embedding_seconds"], 0)
        self.assertGreaterEqual(timings["qdrant_retrieval_seconds"], 0)

    def test_source_filter_and_repeatability(self) -> None:
        self._store_sample_chunks()
        first = semantic_search(
            "पृथ्वीराज चौहानबारे बताउनुहोस्",
            self.client,
            self.model,
            top_k=10,
            source=str(self.pdf_a),
            config=self.config,
        )
        second = semantic_search(
            "पृथ्वीराज चौहानबारे बताउनुहोस्",
            self.client,
            self.model,
            top_k=10,
            source=str(self.pdf_a),
            config=self.config,
        )
        self.assertEqual(len(first), 2)
        self.assertTrue(all(result.source == str(self.pdf_a) for result in first))
        self.assertEqual(
            [(result.point_id, result.score) for result in first],
            [(result.point_id, result.score) for result in second],
        )

    def test_non_corpus_books_are_excluded_from_search(self) -> None:
        excluded = Document(
            page_content="यो बाहिरको पुस्तकको परीक्षण अंश हो।",
            metadata={
                "source": str(self.pdf_a.parent / "sahityaras-aananda-sataka.pdf"),
                "source_filename": "sahityaras-aananda-sataka.pdf",
                "page": 1,
                "chunk_index": 1,
            },
        )
        insert_embedded_chunks(
            self.client,
            [excluded],
            [[1.0, 0.0, 0.0] + [0.0] * (EMBEDDING_DIMENSION - 3)],
            self.pdf_a,
            config=self.config,
            document_id="0238ea545ea0a1d31d121fb7d6ab0a4b75186432200b854890cf734aa3a4ba32",
        )

        results = semantic_search(
            "यो बाहिरको पुस्तकको परीक्षण अंश",
            self.client,
            self.model,
            config=self.config,
        )

        self.assertEqual(results, [])

    def test_explicit_nepali_page_hint_filters_physical_or_printed_page(self) -> None:
        self._store_sample_chunks()
        continuation = Document(
            page_content="शकुन्तलाले त्यसको जवाफ दिइन्।",
            metadata={
                "source": str(self.pdf_a),
                "source_filename": self.pdf_a.name,
                "page": 13,
                "printed_page": "९",
                "chunk_index": 31,
                "extraction_method": "ocr",
            },
        )
        insert_embedded_chunks(
            self.client,
            [continuation],
            [[1.0, 0.0, 0.0] + [0.0] * (EMBEDDING_DIMENSION - 3)],
            self.pdf_a,
            config=self.config,
            document_id="0238ea545ea0a1d31d121fb7d6ab0a4b75186432200b854890cf734aa3a4ba32",
        )
        self.assertEqual(extract_page_number_hint("पृष्ठ ८ मा भेटबारे बताउनुहोस्"), 8)
        self.assertEqual(extract_page_number_hint("Page 8: what happened?"), 8)
        self.assertIsNone(extract_page_number_hint("शकुन्तलालाई कहाँ भेटियो?"))

        results = semantic_search(
            "पृष्ठ ८ मा दुष्यन्त र शकुन्तलाको भेट कहाँ भयो?",
            self.client,
            self.model,
            page_number_hint=8,
            config=self.config,
        )

        self.assertEqual({result.page for result in results}, {12, 13})
        self.assertEqual({result.printed_page for result in results}, {"८", "९"})

    def test_invalid_page_hint_is_rejected(self) -> None:
        for value in (0, -1, True, "3"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                semantic_search(
                    "valid", self.client, self.model, page_number_hint=value, config=self.config
                )

    def test_multi_part_question_splits_only_clear_independent_clauses(self) -> None:
        parts = split_multi_part_query(
            "मदन हलासाको नजिक पुग्दा कति समय बितेको थियो, र मदन गएको कति महिनापछि मुना चिन्ता गर्छिन्?"
        )
        self.assertEqual(len(parts), 2)
        self.assertIn("हलासाको नजिक", parts[0])
        self.assertIn("कति महिनापछि", parts[1])
        self.assertEqual(split_multi_part_query("शकुन्तलालाई कहाँ भेटियो?"), ())

    def test_minimum_score_filters_low_relevance_and_keeps_citations(self) -> None:
        self._store_sample_chunks()
        results = semantic_search(
            "पृथ्वीराज चौहानबारे बताउनुहोस्",
            self.client,
            self.model,
            top_k=10,
            minimum_score=0.9,
            config=self.config,
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].page, 12)
        self.assertGreaterEqual(results[0].score, 0.9)

    def test_rejects_invalid_minimum_score(self) -> None:
        for value in (-1.01, 1.01, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                semantic_search(
                    "valid", self.client, self.model, minimum_score=value, config=self.config
                )

    def test_local_lexical_reranker_promotes_matching_nepali_evidence(self) -> None:
        unrelated = RetrievalResult(
            page_content="चम्पाको घरपरिवारको अर्को प्रसङ्ग।", source="a.pdf", page=28,
            printed_page=None, chunk_index=1, extraction_method="ocr",
            extraction_quality=None, review_required=True, quality_flags=[], score=0.84,
            metadata={}, point_id="unrelated",
        )
        relevant = RetrievalResult(
            page_content="उनी फिल्मका गाना ऐनाअगाडि गुनगुनाइरहन्थिन्।", source="a.pdf", page=30,
            printed_page=None, chunk_index=2, extraction_method="ocr",
            extraction_quality=None, review_required=True, quality_flags=[], score=0.78,
            metadata={}, point_id="relevant",
        )
        ranked = rerank_by_lexical_overlap(
            "फिल्मका गाना कहाँ गुनगुनाउँथिन्?", [unrelated, relevant], weight=0.12
        )
        self.assertEqual(ranked[0].point_id, "relevant")
        self.assertEqual(ranked[0].score, 0.78)

    def test_rejects_empty_query_invalid_top_k_and_bad_query_vector(self) -> None:
        for query, top_k in (("  ", 3), ("valid", 0), ("valid", -1)):
            with self.subTest(query=query, top_k=top_k), self.assertRaises(ValueError):
                semantic_search(query, self.client, self.model, top_k=top_k, config=self.config)
        wrong_dimension_model = FixedQueryEmbedding([1.0, 0.0])
        with self.assertRaisesRegex(ValueError, "dimensions"):
            semantic_search("valid", self.client, wrong_dimension_model, config=self.config)


if __name__ == "__main__":
    unittest.main()
