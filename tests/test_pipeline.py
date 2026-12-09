"""Unit and temporary-storage integration tests for the NepRAG pipeline."""

from __future__ import annotations

import tempfile
import unittest
import os
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from neprag.context_builder import BuiltContext, build_context
from neprag.embedding import EmbeddingConfig, EMBEDDING_DIMENSION, embed_chunks
from neprag.generation import GenerationConfig, GenerationError, GenerationResult
from neprag.ingestion_cache import IngestionCache
from neprag.ocr_corrections import OCRCorrection
from neprag.pipeline import (
    _compact_retrieved_context,
    _local_generation_performance_fields,
    _search_question_and_clauses,
    answer_question,
    ingest_pdf,
)
from neprag.qdrant_store import (
    QdrantConfig,
    count_points,
    insert_embedded_chunks,
    open_qdrant,
    chunk_point_ids,
    document_identity,
    point_ids_exist,
)
from neprag.retrieval import RetrievalResult


def sample_pages() -> list[Document]:
    return [
        Document(
            page_content="शकुन्तला र दुष्यन्तको भेट आश्रममा भयो।",
            metadata={
                "source": "/tmp/sample.pdf",
                "source_filename": "sample.pdf",
                "page": 4,
                "printed_page": "३",
                "extraction_method": "native",
            },
        ),
        Document(
            page_content="",
            metadata={"page": 5, "extraction_method": "none"},
        ),
    ]


def sample_retrieval() -> RetrievalResult:
    return RetrievalResult(
        page_content="शकुन्तला र दुष्यन्तको भेट आश्रममा भयो।",
        source="/tmp/sample.pdf",
        page=4,
        printed_page="३",
        chunk_index=7,
        extraction_method="native",
        extraction_quality="native_passed_basic_checks",
        review_required=False,
        quality_flags=[],
        score=0.83,
        metadata={
            "source": "/tmp/sample.pdf",
            "source_filename": "sample.pdf",
            "page": 4,
            "printed_page": "३",
            "chunk_index": 7,
            "extraction_method": "native",
        },
        point_id="point-7",
    )


class FakeTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        tokens = list(range(len(text.split())))
        return [101, *tokens, 102] if add_special_tokens else tokens


class FakeEmbeddings:
    def __init__(self):
        self.client = SimpleNamespace(tokenizer=FakeTokenizer())

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        value = 1 / math.sqrt(EMBEDDING_DIMENSION)
        return [[value] * EMBEDDING_DIMENSION for _ in texts]


class PipelineTests(unittest.TestCase):
    def setUp(self):
        cache_patch = patch(
            "neprag.pipeline.IngestionCache.from_env",
            return_value=IngestionCache(enabled=False),
        )
        cache_patch.start()
        self.addCleanup(cache_patch.stop)

    def test_query_relevant_context_excerpt_keeps_page_metadata_and_reduces_noise(self) -> None:
        source = sample_retrieval()
        source = source.__class__(
            **{
                **source.__dict__,
                "page_content": (
                    "चम्पाले ठाँट सिँगार गर्थिन्। उनी फिल्मका गाना ऐनाअगाडि गुनगुनाउँथिन्।"
                    + "\n\n"
                    + "सासूबुहारीहरूले अरू विषयमा लामो कुराकानी गरे। " * 8
                ),
            }
        )

        excerpt = _compact_retrieved_context(
            "चम्पाले फिल्मका गाना कहाँ गुनगुनाउँथिन्?", [source]
        )[0]

        self.assertIn("फिल्मका गाना ऐनाअगाडि गुनगुनाउँथिन्", excerpt.page_content)
        self.assertNotIn("सासूबुहारीहरूले अरू विषयमा", excerpt.page_content)
        self.assertLess(len(excerpt.page_content), len(source.page_content) * 0.75)
        self.assertEqual(excerpt.point_id, source.point_id)
        self.assertEqual(excerpt.source, source.source)
        self.assertEqual(excerpt.page, source.page)
        self.assertEqual(excerpt.metadata, source.metadata)

    def test_clause_context_keeps_distinct_munamadan_evidence_for_both_parts(self) -> None:
        first = sample_retrieval()
        first = replace(
            first,
            page_content="एक मैहनापछि मदन पुगे ह्लासाको नजीक।",
            page=23,
            chunk_index=35,
            point_id="munamadan-p23-c35",
            metadata={**first.metadata, "page": 23, "chunk_index": 35},
        )
        second = replace(
            first,
            page_content="छ मैहना भयो खसम हजूर! गएको ह्लासामा, बिर्स्यो पो क्यार?",
            page=26,
            chunk_index=40,
            point_id="munamadan-p26-c40",
            metadata={**first.metadata, "page": 26, "chunk_index": 40},
        )
        distractor = replace(
            first,
            page_content="मदन र मुना एकअर्कालाई सम्झन्छन्।",
            page=11,
            chunk_index=14,
            point_id="munamadan-p11-c14",
            metadata={**first.metadata, "page": 11, "chunk_index": 14},
        )
        question = "मदन हलासाको नजिक पुग्दा कति समय बितेको थियो, र मदन गएको कति महिनापछि मुना आफ्नो पर्खाइबारे चिन्ता गर्छिन्?"
        selected = _compact_retrieved_context(
            question,
            [distractor, first, second],
            clause_rankings=[[first, distractor], [distractor, second, first]],
        )
        self.assertEqual([item.point_id for item in selected], [first.point_id, second.point_id])
        self.assertEqual([item.page for item in selected], [23, 26])

    def test_query_context_keeps_full_passage_without_lexical_match(self) -> None:
        source = sample_retrieval()
        self.assertEqual(
            _compact_retrieved_context("असम्बन्धित प्रश्न", [source]),
            [source],
        )

    def test_explanation_question_keeps_the_complete_causal_passage(self) -> None:
        source = sample_retrieval()
        full_text = (
            "नछाडी जानोस् हे मेरा प्राण! अकेली मलाई,\n"
            "मनको वनमा ननिभ्ने गरी विरह जलाई।\n"
            "लोचनका तारा हे मेरा प्यारा।"
        )
        source = replace(source, page_content=full_text)
        decoy = replace(
            source,
            page=12,
            chunk_index=8,
            page_content="असम्बन्धित दृश्यको लामो वर्णन। " * 20,
            point_id="decoy",
        )

        compacted = _compact_retrieved_context(
            "मुना मदनलाई नछाडी जान किन अनुरोध गर्छिन्?", [source, decoy]
        )

        self.assertEqual(compacted[0].page_content, full_text)
        self.assertEqual(compacted[0].point_id, source.point_id)

    def test_author_query_keeps_answer_name_when_compacting_title_passage(self) -> None:
        source = sample_retrieval()
        source = source.__class__(
            **{
                **source.__dict__,
                "page_content": "मुनामदन\n(खण्डकाव्य)\nलक्ष्मीप्रसाद देवकोटा\nसाहित्यरस",
                "source": "/books/munamadan.pdf",
                "metadata": {
                    **source.metadata,
                    "source": "/books/munamadan.pdf",
                    "source_filename": "munamadan.pdf",
                },
            }
        )

        compacted = _compact_retrieved_context("मुनामदनका लेखक को हुन्?", [source])[0]

        self.assertEqual(compacted.page_content, "लक्ष्मीप्रसाद देवकोटा")
        self.assertEqual(compacted.page, source.page)
        self.assertEqual(compacted.source, source.source)

    def test_generation_context_keeps_two_top_ranked_passages(self) -> None:
        first = sample_retrieval()
        second = first.__class__(**{**first.__dict__, "point_id": "point-8"})
        third = first.__class__(**{**first.__dict__, "point_id": "point-9"})

        selected = _compact_retrieved_context("Compare both passages", [first, second, third])

        self.assertEqual([item.point_id for item in selected], ["point-7", "point-8"])

    def test_page_question_keeps_relevant_sentences_and_following_printed_page(self) -> None:
        base = sample_retrieval()
        first = base.__class__(
            **{
                **base.__dict__,
                "page_content": (
                    "सुब्बाबाजे उठेर टेबिलअगाडि उभिए। उनले ऐनाअगाडि आफ्नो चेहरा जाँचे। "
                    "अलिकति जिल्ल परे। " + "छिमेकीले लामो असम्बन्धित प्रसङ्ग सुनाए। " * 8
                ),
                "page": 8,
                "printed_page": "३",
                "chunk_index": 11,
                "point_id": "champa-page-3",
            }
        )
        second = first.__class__(
            **{
                **first.__dict__,
                "page_content": (
                    "राम्रो भन्या' त व्यास ऋषिजस्तो त हो नि! दारी फुलेको अनि निधारमा चाउरी परेको।"
                    "\n\nपछि लामो असम्बन्धित प्रसङ्ग।"
                ),
                "page": 9,
                "printed_page": "४",
                "chunk_index": 14,
                "point_id": "champa-page-4",
            }
        )
        question = (
            "पृष्ठ ३ मा सुब्बाबाजेले आफ्नो अनुहार र रूपबारे चम्पासँग कुरा गर्दा के प्रतिक्रिया दिन्छन्? "
            "चम्पाले उनलाई कसरी जवाफ दिन्छिन्?"
        )

        selected = _compact_retrieved_context(
            question, [first, second], page_number_hint=3
        )
        context = build_context(selected, max_chars=800)

        self.assertEqual([source.physical_page for source in context.sources], [8, 9])
        self.assertIn("ऐनाअगाडि आफ्नो चेहरा जाँचे", context.context)
        self.assertIn("दारी फुलेको", context.context)
        self.assertNotIn("लामो असम्बन्धित प्रसङ्ग", context.context)

    def test_page_question_keeps_lower_ranked_answer_chunk_from_requested_page(self) -> None:
        base = sample_retrieval()
        chunks = [
            base.__class__(
                **{
                    **base.__dict__,
                    "page_content": text,
                    "page": 8,
                    "printed_page": "३",
                    "chunk_index": 10 + index,
                    "score": 0.9 - index * 0.1,
                    "point_id": f"champa-{index}",
                }
            )
            for index, text in (
                (1, "सुब्बाबाजेले ऐनामा आफ्नो अनुहार हेरे।"),
                (2, "उनले हजुरबुबाको मुहारबारे चम्पालाई सोधे।"),
                (
                    3,
                    "हजुरबूबाको मुहारै मलाई ता चौपट्ट हिसी भएको जस्तो लाग्छ। "
                    "मलाई अरू मान्छे चाउरी नपरेको भए पनि कत्ति पनि राम्रो लाग्दैन।\n\n(३)",
                ),
            )
        ]
        question = "पृष्ठ ३ मा सुब्बाबाजे के भन्छन्? चम्पाले के जवाफ दिन्छिन्?"

        selected = _compact_retrieved_context(question, chunks, page_number_hint=3)

        self.assertEqual([item.chunk_index for item in selected], [12, 13])
        self.assertIn("मुहारबारे", selected[0].page_content)
        self.assertIn("हजुरबुबाको मुहारबारे चम्पालाई सोधे", selected[0].page_content)
        self.assertIn("हजुरबूबाको मुहारै मलाई", selected[1].page_content)
        self.assertNotEqual(selected[1].page_content.strip(), "(३)")

    def test_repeat_ingestion_uses_cached_pages_chunks_and_qdrant_points(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pdf = root / "book.pdf"
            pdf.write_bytes(b"unchanged PDF bytes")
            duplicate_pdf = root / "another-upload" / "book.pdf"
            duplicate_pdf.parent.mkdir()
            duplicate_pdf.write_bytes(pdf.read_bytes())
            qdrant_config = QdrantConfig(storage_path=root / "qdrant")
            cache = IngestionCache(root / "cache.sqlite3")
            model = FakeEmbeddings()
            model.embed_documents = Mock(
                side_effect=lambda texts: [
                    [1 / math.sqrt(EMBEDDING_DIMENSION)] * EMBEDDING_DIMENSION
                    for _ in texts
                ]
            )
            pages = [
                Document(
                    page_content="नेपालको इतिहासमा महत्त्वपूर्ण घटना।",
                    metadata={
                        "source": str(pdf.resolve()),
                        "source_filename": pdf.name,
                        "page": 2,
                        "extraction_method": "native",
                        "review_required": False,
                    },
                )
            ]
            client = open_qdrant(qdrant_config)
            with (
                patch("neprag.pipeline.load_pdf", return_value=pages) as load_pdf_mock,
                patch("neprag.pipeline.load_embedding_model", return_value=model) as load_model_mock,
                patch("neprag.pipeline.embed_chunks", wraps=embed_chunks) as embed_mock,
                patch(
                    "neprag.pipeline.insert_embedded_chunks",
                    wraps=insert_embedded_chunks,
                ) as upsert_mock,
            ):
                first = ingest_pdf(
                    pdf,
                    qdrant_client=client,
                    qdrant_config=qdrant_config,
                    ingestion_cache=cache,
                )
                second = ingest_pdf(
                    duplicate_pdf,
                    qdrant_client=client,
                    qdrant_config=qdrant_config,
                    ingestion_cache=IngestionCache(root / "cache.sqlite3"),
                )
                self.assertEqual(load_pdf_mock.call_count, 1)
                self.assertEqual(load_model_mock.call_count, 1)
                self.assertEqual(embed_mock.call_count, 1)
                # The content vector is reused, while the changed source path
                # is refreshed in the Qdrant payload.
                self.assertEqual(upsert_mock.call_count, 2)
                pdf.write_bytes(b"changed PDF bytes")
                changed = ingest_pdf(
                    pdf,
                    qdrant_client=client,
                    qdrant_config=qdrant_config,
                    ingestion_cache=IngestionCache(root / "cache.sqlite3"),
                )

            self.assertEqual(first.filename, second.filename)
            self.assertEqual(first.page_count, second.page_count)
            self.assertEqual(first.chunk_count, second.chunk_count)
            self.assertEqual(first.upserted_point_count, second.upserted_point_count)
            self.assertEqual(first.chunk_count, 1)
            self.assertEqual(first.upserted_point_count, 1)
            self.assertEqual(upsert_mock.call_count, 3)
            self.assertEqual(load_pdf_mock.call_count, 2)
            self.assertEqual(load_model_mock.call_count, 2)
            self.assertEqual(embed_mock.call_count, 2)
            self.assertEqual(changed.upserted_point_count, 1)
            self.assertEqual(count_points(client, qdrant_config), 2)
            records, _ = client.scroll(
                collection_name=qdrant_config.collection_name,
                limit=1,
                with_payload=True,
                with_vectors=False,
            )
            metadata = records[0].payload["metadata"]
            self.assertEqual(metadata["page"], 2)
            self.assertEqual(metadata["extraction_method"], "native")
            self.assertFalse(metadata["review_required"])
            client.close()

    def test_cached_index_with_corrupt_payload_is_repaired_before_success(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pdf = root / "book.pdf"
            pdf.write_bytes(b"repairable source PDF")
            config = QdrantConfig(storage_path=root / "qdrant")
            cache = IngestionCache(root / "cache.sqlite3")
            model = FakeEmbeddings()
            page = Document(
                page_content="नेपालको कथा।",
                metadata={
                    "source": str(pdf.resolve()),
                    "source_filename": pdf.name,
                    "page": 1,
                    "extraction_method": "native",
                    "review_required": False,
                },
            )
            client = open_qdrant(config)
            with patch("neprag.pipeline.load_pdf", return_value=[page]), patch(
                "neprag.pipeline.embed_chunks", wraps=embed_chunks
            ) as embed_mock:
                first = ingest_pdf(
                    pdf,
                    embedding_model=model,
                    qdrant_client=client,
                    qdrant_config=config,
                    ingestion_cache=cache,
                )
                points, _ = client.scroll(
                    collection_name=config.collection_name,
                    limit=10,
                    with_payload=True,
                    with_vectors=False,
                )
                point_ids = [str(point.id) for point in points]
                self.assertEqual(len(point_ids), first.chunk_count)
                client.set_payload(
                    collection_name=config.collection_name,
                    payload={"page_content": "corrupted cached passage"},
                    points=[point_ids[0]],
                    wait=True,
                )
                repaired = ingest_pdf(
                    pdf,
                    embedding_model=model,
                    qdrant_client=client,
                    qdrant_config=config,
                    ingestion_cache=IngestionCache(root / "cache.sqlite3"),
                )

            self.assertEqual(first.chunk_count, repaired.chunk_count)
            self.assertEqual(embed_mock.call_count, 2)
            repaired_point = client.retrieve(
                collection_name=config.collection_name,
                ids=point_ids,
                with_payload=True,
                with_vectors=True,
            )[0]
            self.assertEqual(repaired_point.payload["page_content"], "नेपालको कथा।")
            self.assertAlmostEqual(
                sum(value * value for value in repaired_point.vector) ** 0.5,
                1.0,
                places=5,
            )
            client.close()

    def test_chunk_configuration_change_replaces_stale_points_for_same_pdf(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pdf = root / "book.pdf"
            pdf.write_bytes(b"stable source PDF")
            config = QdrantConfig(storage_path=root / "qdrant")
            cache = IngestionCache(root / "cache.sqlite3")
            model = FakeEmbeddings()
            page = Document(
                page_content=" ".join(f"नेपालीशब्द{index}" for index in range(70)),
                metadata={
                    "source": str(pdf.resolve()),
                    "source_filename": pdf.name,
                    "page": 1,
                    "extraction_method": "native",
                },
            )
            client = open_qdrant(config)
            with patch("neprag.pipeline.load_pdf", return_value=[page]):
                first = ingest_pdf(
                    pdf,
                    embedding_model=model,
                    qdrant_client=client,
                    qdrant_config=config,
                    ingestion_cache=cache,
                    chunk_size=10,
                    chunk_overlap=2,
                )
                second = ingest_pdf(
                    pdf,
                    embedding_model=model,
                    qdrant_client=client,
                    qdrant_config=config,
                    ingestion_cache=IngestionCache(root / "cache.sqlite3"),
                    chunk_size=14,
                    chunk_overlap=3,
                )

            self.assertNotEqual(first.chunk_count, second.chunk_count)
            self.assertEqual(count_points(client, config), second.chunk_count)
            client.close()

    def test_correction_migration_can_defer_stale_cleanup_until_verified(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pdf = root / "book.pdf"
            pdf.write_bytes(b"source PDF")
            document_id = document_identity(pdf)
            config = QdrantConfig(storage_path=root / "qdrant", collection_name="deferred")
            client = open_qdrant(config)
            original = Document(
                page_content="पुरानो शब्द",
                metadata={
                    "source": str(pdf.resolve()),
                    "source_filename": pdf.name,
                    "page": 1,
                    "page_chunk_index": 0,
                    "chunk_start_index": 0,
                    "extraction_method": "ocr",
                },
            )
            old_ids = insert_embedded_chunks(
                client,
                [original],
                [[1 / (EMBEDDING_DIMENSION**0.5)] * EMBEDDING_DIMENSION],
                pdf,
                config=config,
                document_id=document_id,
            )
            correction = OCRCorrection(
                correction_id="test-correction",
                source_filename=pdf.name,
                document_sha256=document_id,
                physical_page=1,
                original_text="पुरानो शब्द",
                corrected_text="सच्याइएको शब्द",
                reason="test fixture",
                verification_source="test fixture",
            )
            model = FakeEmbeddings()
            page = Document(
                page_content="पुरानो शब्द",
                metadata={
                    "source": str(pdf.resolve()),
                    "source_filename": pdf.name,
                    "page": 1,
                    "extraction_method": "ocr",
                },
            )
            with (
                patch("neprag.pipeline.load_pdf", return_value=[page]),
                patch("neprag.pipeline.load_embedding_model", return_value=model),
                patch(
                    "neprag.pipeline.embed_chunks",
                    return_value=[
                        [1 / (EMBEDDING_DIMENSION**0.5)] * EMBEDDING_DIMENSION
                    ],
                ),
                patch("neprag.pipeline.load_ocr_corrections", return_value=(correction,)),
            ):
                ingest_pdf(
                    pdf,
                    embedding_model=model,
                    qdrant_client=client,
                    qdrant_config=config,
                    remove_stale_points=False,
                )
                corrected = Document(
                    page_content="सच्याइएको शब्द",
                    metadata={
                        **page.metadata,
                        "page_chunk_index": 0,
                        "chunk_start_index": 0,
                    },
                )
                new_ids = chunk_point_ids(document_id, [corrected])
                self.assertEqual(count_points(client, config), 2)
                self.assertTrue(point_ids_exist(client, old_ids, config))
                self.assertTrue(point_ids_exist(client, new_ids, config))

                ingest_pdf(
                    pdf,
                    embedding_model=model,
                    qdrant_client=client,
                    qdrant_config=config,
                    remove_stale_points=True,
                )
            self.assertEqual(count_points(client, config), 1)
            self.assertFalse(point_ids_exist(client, old_ids, config))
            client.close()

    def test_multi_part_retrieval_merges_clause_results_and_accumulates_latency(self) -> None:
        first = sample_retrieval()
        second = replace(
            first,
            page_content="मुना छ महिनापछि चिन्ता गर्छिन्।",
            page=26,
            chunk_index=40,
            point_id="second-point",
            score=0.74,
        )
        timings: dict[str, float] = {}
        query_calls: list[str] = []

        def search(query, client, model, **kwargs):
            query_calls.append(query)
            kwargs["timings"]["query_embedding_seconds"] = 0.01
            kwargs["timings"]["qdrant_retrieval_seconds"] = 0.02
            return [first] if len(query_calls) < 3 else [second, first]

        with patch("neprag.pipeline.semantic_search", side_effect=search):
            results, query_count, clause_rankings = _search_question_and_clauses(
                "मदन हलासाको नजिक पुग्दा कति समय बितेको थियो, र मुना कति महिनापछि चिन्ता गर्छिन्?",
                Mock(),
                Mock(),
                top_k=10,
                minimum_score=0.25,
                source=None,
                page_number_hint=None,
                config=QdrantConfig(collection_name="merge_test"),
                timings=timings,
            )

        self.assertEqual(query_count, 3)
        self.assertEqual(len(clause_rankings), 2)
        self.assertEqual(len(query_calls), 3)
        self.assertEqual({result.point_id for result in results}, {first.point_id, second.point_id})
        self.assertEqual(timings["query_embedding_seconds"], 0.03)
        self.assertEqual(timings["qdrant_retrieval_seconds"], 0.06)

    def test_ollama_metadata_maps_token_and_stage_timings(self) -> None:
        fields = _local_generation_performance_fields(
            {
                "prompt_eval_count": 40,
                "eval_count": 9,
                "prompt_eval_duration": 2_000_000_000,
                "eval_duration": 3_000_000_000,
            }
        )
        self.assertEqual(fields["generation_prompt_eval_seconds"], 2.0)
        self.assertEqual(fields["generation_eval_seconds"], 3.0)
        self.assertEqual(fields["generation_prompt_tokens"], 40)
        self.assertEqual(fields["generation_output_tokens"], 9)

    def test_ingestion_orchestrates_components_in_order_and_returns_summary(self) -> None:
        events: list[str] = []
        pages = sample_pages()
        fake_model = FakeEmbeddings()
        fake_client = Mock()
        fake_client.retrieve.return_value = []
        fake_client.scroll.return_value = ([], None)
        config = EmbeddingConfig(batch_size=3)

        def load(path, *, ocr_language, timing_callback):
            events.append("load")
            self.assertEqual(ocr_language, "nep+eng")
            timing_callback("ocr_seconds", 0.125)
            return pages

        def preprocess(documents):
            events.append("preprocess")
            return documents

        def chunk(documents, *, tokenizer, chunk_size, chunk_overlap, timing_callback):
            events.append("chunk")
            self.assertIs(tokenizer, fake_model.client.tokenizer)
            self.assertEqual((chunk_size, chunk_overlap), (200, 50))
            timing_callback("tokenization_seconds", 0.01)
            return [Document(page_content="chunk", metadata=documents[0].metadata)]

        def load_model(settings):
            events.append("load_embedding_model")
            self.assertIs(settings, config)
            return fake_model

        def embed(chunks, model, *, batch_size, expected_dimension):
            events.append("embed")
            self.assertIs(model, fake_model)
            self.assertEqual(batch_size, 3)
            self.assertEqual(expected_dimension, EMBEDDING_DIMENSION)
            return [[1 / math.sqrt(EMBEDDING_DIMENSION)] * EMBEDDING_DIMENSION]

        def open_store(settings):
            events.append("open")
            return fake_client

        def insert(client, chunks, vectors, path, *, config, document_id):
            events.append("upsert")
            self.assertIs(client, fake_client)
            self.assertEqual(len(chunks), len(vectors))
            self.assertEqual(Path(path).name, "story.pdf")
            self.assertEqual(document_id, "document-digest")
            return ["point-1"]

        with (
            patch("neprag.pipeline.load_pdf", side_effect=load),
            patch("neprag.pipeline.document_identity", return_value="document-digest"),
            patch("neprag.pipeline.preprocess_documents", side_effect=preprocess),
            patch("neprag.pipeline.chunk_documents", side_effect=chunk),
            patch("neprag.pipeline.load_embedding_model", side_effect=load_model),
            patch("neprag.pipeline.embed_chunks", side_effect=embed),
            patch("neprag.pipeline.open_qdrant", side_effect=open_store),
            patch("neprag.pipeline.insert_embedded_chunks", side_effect=insert),
            patch("neprag.pipeline.verify_indexed_chunks"),
            patch("neprag.pipeline.log_performance") as performance_log,
        ):
            result = ingest_pdf(
                "/tmp/story.pdf",
                embedding_config=config,
                chunk_size=200,
                chunk_overlap=50,
            )

        self.assertEqual(
            events,
            ["load", "preprocess", "load_embedding_model", "chunk", "open", "embed", "upsert"],
        )
        self.assertEqual(result.filename, "story.pdf")
        self.assertEqual(result.page_count, 2)
        self.assertEqual(result.empty_page_count, 1)
        self.assertEqual(result.chunk_count, 1)
        self.assertEqual(result.upserted_point_count, 1)
        self.assertEqual(result.extraction_method_counts, {"native": 1, "none": 1})
        fake_client.close.assert_called_once_with()
        self.assertEqual(performance_log.call_args.args[1], "ingestion_complete")
        self.assertEqual(performance_log.call_args.kwargs["document_id"], "document-digest")
        self.assertEqual(performance_log.call_args.kwargs["chunk_count"], 1)
        self.assertEqual(performance_log.call_args.kwargs["ocr_seconds"], 0.125)
        self.assertGreaterEqual(
            performance_log.call_args.kwargs["total_ingestion_seconds"], 0
        )

    def test_fixed_nepali_model_is_shared_by_ingestion_query_and_collection(self) -> None:
        class NepaliFakeEmbeddings:
            def __init__(self):
                self.document_calls = 0
                self.query_calls = 0
                self.client = SimpleNamespace(tokenizer=FakeTokenizer())

            def embed_documents(self, texts):
                self.document_calls += len(texts)
                return [[0.01] * EMBEDDING_DIMENSION for _ in texts]

            def embed_query(self, text):
                self.query_calls += 1
                return [0.01] * EMBEDDING_DIMENSION

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pdf = root / "champa_print.pdf"
            pdf.write_bytes(b"local test PDF")
            embedding_config = EmbeddingConfig()
            qdrant_config = QdrantConfig(storage_path=root / "qdrant")
            model = NepaliFakeEmbeddings()
            pages = [
                Document(
                    page_content="नेपालको इतिहास।",
                    metadata={
                        "source": str(pdf.resolve()),
                        "source_filename": pdf.name,
                        "page": 1,
                        "extraction_method": "native",
                    },
                )
            ]

            with (
                patch("neprag.pipeline.load_pdf", return_value=pages),
                patch(
                    "neprag.pipeline.document_identity",
                    return_value="0238ea545ea0a1d31d121fb7d6ab0a4b75186432200b854890cf734aa3a4ba32",
                ),
            ):
                ingest_pdf(
                    pdf,
                    embedding_model=model,
                    embedding_config=embedding_config,
                    qdrant_config=qdrant_config,
                )

            with patch(
                "neprag.pipeline.generate_answer",
                side_effect=lambda question, context, config: GenerationResult(
                    "नेपालको इतिहास [1]",
                    context.sources,
                    GenerationConfig().model_name,
                    {},
                ),
            ):
                result = answer_question(
                    "नेपालको इतिहास के हो?",
                    embedding_model=model,
                    embedding_config=embedding_config,
                    qdrant_config=qdrant_config,
                )

            client = open_qdrant(qdrant_config)
            try:
                self.assertEqual(count_points(client, qdrant_config), 1)
                self.assertEqual(
                    client.get_collection(qdrant_config.collection_name).config.params.vectors.size,
                    EMBEDDING_DIMENSION,
                )
            finally:
                client.close()

            self.assertEqual(model.document_calls, 1)
            self.assertEqual(model.query_calls, 1)
            self.assertEqual(result.retrieval_metadata["retrieved_count"], 1)
            self.assertEqual(
                qdrant_config.collection_name,
                "neprag_chunks_nepali_v1",
            )

    def test_rejects_legacy_embedding_dimension_in_collection_config(self) -> None:
        with self.assertRaisesRegex(ValueError, "must use 768 dimensions"):
            QdrantConfig(collection_name="invalid_dimension", vector_size=1024)

    def test_empty_pdf_skips_model_and_qdrant(self) -> None:
        with (
            patch("neprag.pipeline.load_pdf", return_value=[]),
            patch("neprag.pipeline.document_identity", return_value="empty-digest"),
            patch("neprag.pipeline.preprocess_documents", return_value=[]),
            patch("neprag.pipeline.chunk_documents", return_value=[]),
            patch("neprag.pipeline.load_embedding_model") as load_model,
            patch("neprag.pipeline.open_qdrant") as open_store,
        ):
            result = ingest_pdf("/tmp/empty.pdf")
        self.assertEqual(result.page_count, 0)
        self.assertEqual(result.chunk_count, 0)
        self.assertEqual(result.upserted_point_count, 0)
        load_model.assert_not_called()
        open_store.assert_not_called()

    def test_duplicate_ingestion_upserts_existing_points_and_documents_coexist(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first_pdf = root / "one.pdf"
            second_pdf = root / "two.pdf"
            first_pdf.write_bytes(b"first PDF bytes")
            second_pdf.write_bytes(b"second PDF bytes")
            config = QdrantConfig(
                storage_path=root / "qdrant",
                collection_name="pipeline_test",
            )
            def load_pages(path, *, ocr_language, timing_callback):
                self.assertEqual(ocr_language, "nep+eng")
                self.assertIsNotNone(timing_callback)
                pdf = Path(path)
                return [
                    Document(
                        page_content="स्थिर परीक्षण पाठ।",
                        metadata={
                            "source": str(pdf.resolve()),
                            "source_filename": pdf.name,
                            "page": 1,
                            "extraction_method": "native",
                        },
                    )
                ]
            with (
                patch("neprag.pipeline.load_pdf", side_effect=load_pages),
                patch("neprag.pipeline.load_embedding_model", return_value=FakeEmbeddings()),
            ):
                first = ingest_pdf(first_pdf, qdrant_config=config)
                duplicate = ingest_pdf(first_pdf, qdrant_config=config)
                second = ingest_pdf(second_pdf, qdrant_config=config)

            client = open_qdrant(config)
            try:
                self.assertEqual(count_points(client, config), 2)
            finally:
                client.close()
            self.assertEqual(first.upserted_point_count, 1)
            self.assertEqual(duplicate.upserted_point_count, 1)
            self.assertEqual(second.upserted_point_count, 1)

    def test_question_answering_orchestrates_retrieval_context_and_generation(self) -> None:
        events: list[str] = []
        fake_model = FakeEmbeddings()
        fake_client = Mock()
        retrieved = sample_retrieval()

        def open_store(config):
            events.append("open")
            return fake_client

        def load_model(config):
            events.append("load_embedding_model")
            return fake_model

        def search(question, client, model, **kwargs):
            events.append("search")
            self.assertEqual(question, "शकुन्तलालाई कहाँ भेटियो?")
            self.assertIs(client, fake_client)
            self.assertIs(model, fake_model)
            self.assertEqual(kwargs["top_k"], 3)
            self.assertEqual(kwargs["source"], "/tmp/sample.pdf")
            self.assertIsNone(kwargs["page_number_hint"])
            kwargs["timings"].update(
                query_embedding_seconds=0.01,
                qdrant_retrieval_seconds=0.02,
            )
            return [retrieved]

        def make_context(results, **kwargs):
            events.append("context")
            return build_context(results, **kwargs)

        def generation(question, context, *, config):
            events.append("generate")
            self.assertIsInstance(context, BuiltContext)
            self.assertIn("शकुन्तला", context.context)
            self.assertEqual(config.model_name, GenerationConfig().model_name)
            return GenerationResult(
                answer="आश्रममा [1]",
                citations_used=(context.sources[0],),
                model_name=GenerationConfig().model_name,
                response_metadata={
                    "prompt_eval_duration": 2_000_000_000,
                    "eval_duration": 3_000_000_000,
                    "prompt_eval_count": 50,
                    "eval_count": 8,
                },
            )

        with (
            patch("neprag.pipeline.load_embedding_model", side_effect=load_model),
            patch("neprag.pipeline.open_qdrant", side_effect=open_store),
            patch("neprag.pipeline.semantic_search", side_effect=search),
            patch("neprag.pipeline.build_context", side_effect=make_context),
            patch("neprag.pipeline.generate_answer", side_effect=generation),
            patch("neprag.pipeline.log_performance") as performance_log,
        ):
            result = answer_question(
                "शकुन्तलालाई कहाँ भेटियो?",
                qdrant_config=QdrantConfig(collection_name="injected"),
                generation_config=GenerationConfig(),
                top_k=3,
                source="/tmp/sample.pdf",
                request_id="request-test",
            )

        self.assertEqual(
            events,
            ["load_embedding_model", "open", "search", "context", "generate"],
        )
        self.assertEqual(result.answer, "आश्रममा [1]")
        self.assertEqual(result.citations_used[0].physical_page, 4)
        self.assertEqual(result.citations_used[0].printed_page, "३")
        self.assertEqual(result.source_references[0].source_filename, "sample.pdf")
        self.assertEqual(result.retrieved_results[0].score, 0.83)
        self.assertEqual(result.retrieval_metadata["retrieved_count"], 1)
        self.assertEqual(result.retrieval_metadata["context_character_count"], len(build_context([retrieved]).context))
        self.assertIn("eval_count", result.response_metadata)
        fake_client.close.assert_called_once_with()
        fields = performance_log.call_args.kwargs
        self.assertEqual(performance_log.call_args.args[1], "question_answering_pipeline")
        self.assertEqual(fields["request_id"], "request-test")
        self.assertEqual(fields["retrieved_document_count"], 1)
        self.assertEqual(fields["retrieved_chunk_count"], 1)
        self.assertEqual(fields["query_embedding_seconds"], 0.01)
        self.assertEqual(fields["qdrant_retrieval_seconds"], 0.02)
        self.assertEqual(fields["generation_prompt_eval_seconds"], 2.0)
        self.assertEqual(fields["generation_eval_seconds"], 3.0)
        self.assertEqual(fields["generation_prompt_tokens"], 50)
        self.assertEqual(fields["generation_output_tokens"], 8)

    @unittest.skipUnless(
        os.getenv("NEPRAG_RUN_OLLAMA_INTEGRATION") == "1",
        "Set NEPRAG_RUN_OLLAMA_INTEGRATION=1 with local Ollama available",
    )
    def test_live_ollama_answer_flows_through_retrieval_and_rag_pipeline(self) -> None:
        class QueryEmbeddings:
            def embed_query(self, text: str) -> list[float]:
                return [1.0] + [0.0] * (EMBEDDING_DIMENSION - 1)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pdf = root / "sample.pdf"
            pdf.write_bytes(b"integration fixture; not parsed")
            config = QdrantConfig(storage_path=root / "qdrant", collection_name="llama_live")
            client = open_qdrant(config)
            chunk = Document(
                page_content="शकुन्तलाको भेट आश्रममा दुष्यन्तसँग भयो।",
                metadata={
                    "source": str(pdf),
                    "source_filename": pdf.name,
                    "page": 86,
                    "printed_page": "८१",
                    "chunk_index": 0,
                },
            )
            insert_embedded_chunks(
                client,
                [chunk],
                [[1.0] + [0.0] * (EMBEDDING_DIMENSION - 1)],
                pdf,
                config=config,
            )
            try:
                result = answer_question(
                    "शकुन्तलालाई कहाँ भेटियो?",
                    embedding_model=QueryEmbeddings(),
                    qdrant_client=client,
                    qdrant_config=config,
                    generation_config=GenerationConfig(),
                    top_k=1,
                )
            finally:
                client.close()

        self.assertTrue(any("\u0900" <= char <= "\u097f" for char in result.answer))
        self.assertIn("[1]", result.answer)
        self.assertEqual(result.citations_used[0].physical_page, 86)
        self.assertEqual(result.model_name, GenerationConfig().model_name)

    def test_injected_qdrant_client_is_not_closed(self) -> None:
        client = Mock()
        generated_context = build_context([sample_retrieval()])
        with (
            patch("neprag.pipeline.load_embedding_model", return_value=FakeEmbeddings()),
            patch("neprag.pipeline.semantic_search", return_value=[sample_retrieval()]),
            patch(
                "neprag.pipeline.generate_answer",
                return_value=GenerationResult(
                    "उत्तर [1]", generated_context.sources, GenerationConfig().model_name, {}
                ),
            ),
        ):
            answer_question("प्रश्न", qdrant_client=client, embedding_model=FakeEmbeddings())
        client.close.assert_not_called()

    def test_empty_question_fails_before_loading_dependencies(self) -> None:
        with patch("neprag.pipeline.load_embedding_model") as load_model:
            with self.assertRaisesRegex(ValueError, "question"):
                answer_question("  ")
        load_model.assert_not_called()

    def test_dependency_service_and_generation_errors_propagate(self) -> None:
        with (
            patch("neprag.pipeline.document_identity", return_value="story-digest"),
            patch("neprag.pipeline.load_pdf", return_value=sample_pages()),
            patch("neprag.pipeline.preprocess_documents", side_effect=RuntimeError("OCR unavailable")),
        ):
            with self.assertRaisesRegex(RuntimeError, "OCR unavailable"):
                ingest_pdf("/tmp/story.pdf")

        with (
            patch("neprag.pipeline.load_embedding_model", side_effect=ImportError("embedding dependency missing")),
            patch("neprag.pipeline.document_identity", return_value="document-digest"),
        ):
            with (
                patch("neprag.pipeline.load_pdf", return_value=sample_pages()),
                patch("neprag.pipeline.preprocess_documents", side_effect=lambda docs: docs),
                patch(
                    "neprag.pipeline.chunk_documents",
                    return_value=[Document(page_content="chunk", metadata={"page": 1})],
                ),
            ):
                with self.assertRaisesRegex(ImportError, "embedding dependency missing"):
                    ingest_pdf("/tmp/story.pdf")

        with (
            patch("neprag.pipeline.load_embedding_model", return_value=FakeEmbeddings()),
            patch("neprag.pipeline.document_identity", return_value="document-digest"),
            patch("neprag.pipeline.open_qdrant", side_effect=RuntimeError("Qdrant unavailable")),
            patch("neprag.pipeline.load_pdf", return_value=sample_pages()),
            patch("neprag.pipeline.preprocess_documents", side_effect=lambda docs: docs),
            patch(
                "neprag.pipeline.chunk_documents",
                return_value=[Document(page_content="chunk", metadata={"page": 1})],
            ),
            patch(
                "neprag.pipeline.embed_chunks",
                return_value=[[1 / math.sqrt(EMBEDDING_DIMENSION)] * EMBEDDING_DIMENSION],
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "Qdrant unavailable"):
                ingest_pdf("/tmp/story.pdf")

        fake_client = Mock()
        with (
            patch("neprag.pipeline.load_embedding_model", return_value=FakeEmbeddings()),
            patch("neprag.pipeline.open_qdrant", return_value=fake_client),
            patch("neprag.pipeline.semantic_search", side_effect=GenerationError("Ollama unavailable")),
        ):
            with self.assertRaisesRegex(GenerationError, "Ollama unavailable"):
                answer_question("प्रश्न")
        fake_client.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
