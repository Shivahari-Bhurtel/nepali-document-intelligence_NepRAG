"""HTTP-level tests for the FastAPI adapter, with pipeline calls mocked."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from neprag.api import ApiSettings, AppResources, _load_resources, create_app
from neprag.context_builder import ContextReference
from neprag.embedding import EMBEDDING_DIMENSION, EMBEDDING_MODEL
from neprag.generation import GenerationConfig, GenerationConnectionError
from neprag.pipeline import QuestionAnswerResult
from neprag.qdrant_store import QdrantConfig


def resources(client: object | None = None) -> AppResources:
    return AppResources(
        embedding_model=object(),
        qdrant_client=client or Mock(),
        qdrant_config=QdrantConfig(collection_name="api_test"),
        generation_config=GenerationConfig(),
        operation_lock=Lock(),
    )


def reference() -> ContextReference:
    return ContextReference(
        reference_id=1,
        source="/library/test.pdf",
        source_filename="test.pdf",
        physical_page=7,
        printed_page="५",
        chunk_index=2,
        extraction_method="ocr",
        extraction_quality="needs_review",
        review_required=True,
        quality_flags=["ocr_used"],
        score=0.91,
        point_id="point-1",
        metadata={"document_id": "doc-1"},
    )


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.api_settings = ApiSettings(
            cors_origins=("http://localhost:5173",),
        )
        self.fake_qdrant = Mock()
        self.app_resources = resources(self.fake_qdrant)
        self.app = create_app(
            settings=self.api_settings,
            resources_factory=lambda: self.app_resources,
        )
        self.client = TestClient(self.app)
        self.client.__enter__()

    def tearDown(self) -> None:
        self.client.__exit__(None, None, None)
        self.temp_dir.cleanup()

    def test_startup_uses_fixed_nepali_embedding_and_versioned_collection(self) -> None:
        with (
            patch.dict(
                os.environ,
                {
                    "NEPRAG_QDRANT_COLLECTION": "api_chunks",
                    "NEPRAG_QDRANT_COLLECTION_VERSION": "v3",
                },
            ),
            patch("neprag.api.load_embedding_model", return_value=object()) as load_embedding,
            patch("neprag.api.open_qdrant", return_value=Mock()) as open_store,
            patch("neprag.api.build_sparse_retrieval_index", return_value=object()) as build_sparse,
        ):
            resources = _load_resources()

        self.assertEqual(resources.embedding_config.model_name, EMBEDDING_MODEL)
        self.assertEqual(resources.embedding_config.vector_size, EMBEDDING_DIMENSION)
        self.assertIs(load_embedding.call_args.args[0], resources.embedding_config)
        self.assertEqual(resources.qdrant_config.collection_name, "api_chunks_v3")
        self.assertEqual(resources.qdrant_config.vector_size, EMBEDDING_DIMENSION)
        self.assertEqual(resources.qdrant_config.embedding_model, resources.embedding_config.model_name)
        open_store.assert_called_once_with(resources.qdrant_config)
        build_sparse.assert_called_once_with(open_store.return_value, resources.qdrant_config)

    def test_health_reports_local_generation_server_availability(self) -> None:
        class FakeResponse:
            def raise_for_status(self) -> None:
                return None

            def json(self):
                return {"models": [{"name": "gemma4:e4b", "model": "gemma4:e4b"}]}

        class FakeAsyncClient:
            def __init__(self, **kwargs):
                self.timeout = kwargs.get("timeout")

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return None

            async def get(self, url: str):
                self_url = url
                if "127.0.0.1:11434/api/tags" not in self_url:
                    raise AssertionError("health check used an unexpected URL")
                return FakeResponse()

        with patch("neprag.api.httpx.AsyncClient", FakeAsyncClient):
            response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "status": "ok",
                "generation_status": "available",
                "ollama_status": "available",
            },
        )

    def test_health_distinguishes_missing_model_from_unreachable_ollama(self) -> None:
        class FakeResponse:
            def raise_for_status(self) -> None:
                return None

            def json(self):
                return {"models": [{"name": "another-local-model:latest"}]}

        class FakeAsyncClient:
            def __init__(self, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return None

            async def get(self, url: str):
                if url != "http://127.0.0.1:11434/api/tags":
                    raise AssertionError(f"unexpected Ollama health URL: {url}")
                return FakeResponse()

        with patch("neprag.api.httpx.AsyncClient", FakeAsyncClient):
            response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["generation_status"], "model_missing")
        self.assertEqual(response.json()["ollama_status"], "available")

    def test_arbitrary_pdf_ingestion_is_not_available(self) -> None:
        response = self.client.post("/documents/upload")
        self.assertEqual(response.status_code, 404)
        self.assertNotIn("outside-corpus.pdf", str(self.fake_qdrant.upsert.call_args_list))

    def test_chat_preserves_answer_citations_and_source_filter(self) -> None:
        item = reference()
        result = QuestionAnswerResult(
            question="कथामा के हुन्छ?",
            answer="कथाको विवरण [1] मा छ।",
            citations_used=(item,),
            source_references=(item,),
            retrieved_results=(),
            retrieval_metadata={"top_k": 5, "source_filter": "/library/test.pdf"},
            model_name=GenerationConfig().model_name,
            response_metadata={"done": True},
        )
        with (
            patch("neprag.api.answer_question", return_value=result) as answer,
            patch("neprag.api.log_performance") as performance_log,
        ):
            response = self.client.post(
                "/chat",
                json={"question": "कथामा के हुन्छ?", "source": "/library/test.pdf"},
            )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(
            set(body),
            {
                "question",
                "answer",
                "citations",
                "source_references",
                "retrieval_metadata",
                "model_name",
                "response_metadata",
            },
        )
        self.assertEqual(body["citations"][0]["physical_page"], 7)
        self.assertEqual(body["citations"][0]["printed_page"], "५")
        self.assertEqual(body["answer"], "कथाको विवरण [1] मा छ।")
        self.assertEqual(answer.call_args.kwargs["source"], "/library/test.pdf")
        request_id = answer.call_args.kwargs["request_id"]
        self.assertEqual(len(request_id), 32)
        self.assertEqual(performance_log.call_args.args[1], "question_answering_api")
        self.assertEqual(performance_log.call_args.kwargs["request_id"], request_id)
        self.assertIn("lock_wait_seconds", performance_log.call_args.kwargs)
        self.assertIn("total_question_answering_seconds", performance_log.call_args.kwargs)

    def test_rejects_empty_question_and_maps_pipeline_errors(self) -> None:
        empty = self.client.post("/chat", json={"question": "   "})
        self.assertEqual(empty.status_code, 422)
        with (
            patch("neprag.api.answer_question", side_effect=RuntimeError("private detail")) as answer,
            patch("neprag.api.log_performance") as performance_log,
        ):
            failed = self.client.post("/chat", json={"question": "hello"})
        self.assertEqual(failed.status_code, 500)
        self.assertEqual(failed.json()["detail"], "Question answering failed.")
        self.assertNotIn("private detail", failed.text)
        request_id = answer.call_args.kwargs["request_id"]
        self.assertEqual(performance_log.call_args.kwargs["request_id"], request_id)
        self.assertEqual(performance_log.call_args.kwargs["outcome"], "failed")
        with patch(
            "neprag.api.answer_question",
            side_effect=GenerationConnectionError("private Ollama details"),
        ):
            unavailable = self.client.post("/chat", json={"question": "hello"})
        self.assertEqual(unavailable.status_code, 503)
        self.assertNotIn("private Ollama details", unavailable.text)

    def test_document_listing_groups_available_qdrant_metadata(self) -> None:
        point1 = SimpleNamespace(
            payload={"metadata": {"document_id": "0238ea545ea0a1d31d121fb7d6ab0a4b75186432200b854890cf734aa3a4ba32", "source": "/books/champa_print.pdf", "source_filename": "champa_print.pdf", "page": 1}}
        )
        point2 = SimpleNamespace(
            payload={"metadata": {"document_id": "0238ea545ea0a1d31d121fb7d6ab0a4b75186432200b854890cf734aa3a4ba32", "source": "/books/champa_print.pdf", "source_filename": "champa_print.pdf", "page": 3}}
        )
        self.fake_qdrant.scroll.return_value = ([point1, point2], None)
        response = self.client.get("/documents")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["count"], 1)
        document = response.json()["documents"][0]
        self.assertEqual(document["chunk_count"], 2)
        self.assertEqual(document["indexed_page_count"], 2)
        self.assertEqual(document["source"], "/books/champa_print.pdf")

    def test_deleting_an_indexed_raw_pdf_preserves_the_original_book_file(self) -> None:
        raw_dir = Path(self.temp_dir.name) / "raw"
        raw_dir.mkdir(parents=True)
        pdf_path = raw_dir / "champa_print.pdf"
        pdf_path.write_bytes(b"%PDF-1.7\ncontent")
        point = SimpleNamespace(
            payload={"metadata": {"document_id": "0238ea545ea0a1d31d121fb7d6ab0a4b75186432200b854890cf734aa3a4ba32", "source": str(pdf_path)}}
        )
        self.fake_qdrant.scroll.return_value = ([point], None)

        with patch("neprag.api._RAW_PDF_DIR", raw_dir):
            preview = self.client.get("/documents/0238ea545ea0a1d31d121fb7d6ab0a4b75186432200b854890cf734aa3a4ba32/pdf")
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(preview.content, b"%PDF-1.7\ncontent")

        deleted = self.client.delete("/documents/0238ea545ea0a1d121fb7d6ab0a4b75186432200b854890cf734aa3a4ba32")
        self.assertEqual(deleted.status_code, 200)
        self.assertTrue(deleted.json()["deleted"])
        self.fake_qdrant.delete.assert_called_once()
        self.assertTrue(pdf_path.exists())

    def test_indexed_raw_pdf_can_be_opened_but_external_paths_are_rejected(self) -> None:
        raw_dir = Path(self.temp_dir.name) / "raw"
        raw_dir.mkdir()
        pdf_path = raw_dir / "champa_print.pdf"
        pdf_path.write_bytes(b"%PDF-1.7\noriginal")
        point = SimpleNamespace(
            payload={"metadata": {
                "document_id": "0238ea545ea0a1d31d121fb7d6ab0a4b75186432200b854890cf734aa3a4ba32",
                "source": str(pdf_path),
                "source_filename": "champa_print.pdf",
            }}
        )
        self.fake_qdrant.scroll.return_value = ([point], None)

        with patch("neprag.api._RAW_PDF_DIR", raw_dir):
            response = self.client.get("/documents/0238ea545ea0a1d31d121fb7d6ab0a4b75186432200b854890cf734aa3a4ba32/pdf")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"%PDF-1.7\noriginal")

        outside = Path(self.temp_dir.name) / "outside.pdf"
        outside.write_bytes(b"%PDF-1.7\noutside")
        point.payload["metadata"]["source"] = str(outside)
        denied = self.client.get("/documents/0238ea545ea0a1d31d121fb7d6ab0a4b75186432200b854890cf734aa3a4ba32/pdf")
        self.assertEqual(denied.status_code, 404)

    def test_removed_book_is_not_available_for_pdf_view_or_delete(self) -> None:
        point = SimpleNamespace(
            payload={"metadata": {
                "document_id": "legacy-sahityaras-id",
                "source": "/data/raw/sahityaras-aananda-sataka.pdf",
                "source_filename": "sahityaras-aananda-sataka.pdf",
            }}
        )
        self.fake_qdrant.scroll.return_value = ([point], None)

        viewed = self.client.get("/documents/legacy-sahityaras-id/pdf")
        deleted = self.client.delete("/documents/legacy-sahityaras-id")

        self.assertEqual(viewed.status_code, 404)
        self.assertEqual(deleted.status_code, 404)
        self.fake_qdrant.delete.assert_not_called()

    def test_cors_allows_configured_local_frontend_origin(self) -> None:
        response = self.client.options(
            "/chat",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["access-control-allow-origin"], "http://localhost:5173")

    def test_openapi_documents_the_api_routes(self) -> None:
        docs = self.client.get("/docs")
        schema = self.client.get("/openapi.json")
        self.assertEqual(docs.status_code, 200)
        self.assertEqual(schema.status_code, 200)
        self.assertNotIn("/documents/upload", schema.json()["paths"])
        self.assertIn("/chat", schema.json()["paths"])


if __name__ == "__main__":
    unittest.main()
