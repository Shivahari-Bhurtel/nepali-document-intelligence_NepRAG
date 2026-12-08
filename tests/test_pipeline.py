"""Unit and temporary-storage integration tests for the NepRAG pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from neprag.context_builder import BuiltContext, build_context
from neprag.embedding import EmbeddingConfig
from neprag.generation import GenerationConfig, GenerationError, GenerationResult
from neprag.pipeline import (
    _ollama_performance_fields,
    answer_question,
    ingest_pdf,
)
from neprag.qdrant_store import QdrantConfig, count_points, open_qdrant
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


class FakeEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.01] * 1024 for _ in texts]


class PipelineTests(unittest.TestCase):
    def test_ollama_metadata_distinguishes_cold_and_warm_and_uses_usage_counts(self) -> None:
        cold = _ollama_performance_fields(
            {
                "load_duration": 1_000_000_000,
                "prompt_eval_duration": 2_000_000_000,
                "eval_duration": 3_000_000_000,
                "usage_metadata": {"input_tokens": 40, "output_tokens": 9},
            }
        )
        warm = _ollama_performance_fields({"load_duration": 0})

        self.assertEqual(cold["model_load_state"], "cold")
        self.assertEqual(cold["ollama_model_load_seconds"], 1.0)
        self.assertEqual(cold["ollama_prompt_eval_seconds"], 2.0)
        self.assertEqual(cold["ollama_generation_eval_seconds"], 3.0)
        self.assertEqual(cold["ollama_prompt_tokens"], 40)
        self.assertEqual(cold["ollama_generated_tokens"], 9)
        self.assertEqual(warm["model_load_state"], "warm")

    def test_ingestion_orchestrates_components_in_order_and_returns_summary(self) -> None:
        events: list[str] = []
        pages = sample_pages()
        fake_model = FakeEmbeddings()
        fake_client = Mock()
        config = EmbeddingConfig(batch_size=3)

        def load(path, *, ocr_language, timing_callback):
            events.append("load")
            self.assertEqual(ocr_language, "nep+eng")
            timing_callback("ocr_seconds", 0.125)
            return pages

        def preprocess(documents):
            events.append("preprocess")
            return documents

        def chunk(documents, *, chunk_size, chunk_overlap):
            events.append("chunk")
            self.assertEqual((chunk_size, chunk_overlap), (500, 50))
            return [Document(page_content="chunk", metadata=documents[0].metadata)]

        def load_model(settings):
            events.append("load_embedding_model")
            self.assertIs(settings, config)
            return fake_model

        def embed(chunks, model, *, batch_size):
            events.append("embed")
            self.assertIs(model, fake_model)
            self.assertEqual(batch_size, 3)
            return [[0.1] * 1024]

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
            patch("neprag.pipeline.log_performance") as performance_log,
        ):
            result = ingest_pdf(
                "/tmp/story.pdf",
                embedding_config=config,
                chunk_size=500,
                chunk_overlap=50,
            )

        self.assertEqual(
            events,
            ["load", "preprocess", "chunk", "load_embedding_model", "embed", "open", "upsert"],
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

    def test_empty_pdf_skips_model_and_qdrant(self) -> None:
        with (
            patch("neprag.pipeline.load_pdf", return_value=[]),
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
            self.assertEqual(config.model_name, "qwen3:4b")
            return GenerationResult(
                answer="आश्रममा [1]",
                citations_used=(context.sources[0],),
                model_name="qwen3:4b",
                response_metadata={
                    "done": True,
                    "load_duration": 0,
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
        self.assertEqual(result.response_metadata["done"], True)
        fake_client.close.assert_called_once_with()
        fields = performance_log.call_args.kwargs
        self.assertEqual(performance_log.call_args.args[1], "question_answering_pipeline")
        self.assertEqual(fields["request_id"], "request-test")
        self.assertEqual(fields["retrieved_document_count"], 1)
        self.assertEqual(fields["retrieved_chunk_count"], 1)
        self.assertEqual(fields["query_embedding_seconds"], 0.01)
        self.assertEqual(fields["qdrant_retrieval_seconds"], 0.02)
        self.assertEqual(fields["model_load_state"], "warm")
        self.assertEqual(fields["ollama_prompt_eval_seconds"], 2.0)
        self.assertEqual(fields["ollama_generation_eval_seconds"], 3.0)
        self.assertEqual(fields["ollama_prompt_tokens"], 50)
        self.assertEqual(fields["ollama_generated_tokens"], 8)

    def test_injected_qdrant_client_is_not_closed(self) -> None:
        client = Mock()
        generated_context = build_context([sample_retrieval()])
        with (
            patch("neprag.pipeline.load_embedding_model", return_value=FakeEmbeddings()),
            patch("neprag.pipeline.semantic_search", return_value=[sample_retrieval()]),
            patch(
                "neprag.pipeline.generate_answer",
                return_value=GenerationResult("उत्तर [1]", generated_context.sources, "qwen3:4b", {}),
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
            patch("neprag.pipeline.embed_chunks", return_value=[[0.1] * 1024]),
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
