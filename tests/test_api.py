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
from neprag.pipeline import IngestionResult, QuestionAnswerResult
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
            upload_dir=Path(self.temp_dir.name) / "uploads",
            max_upload_bytes=1024,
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
        ):
            resources = _load_resources()

        self.assertEqual(resources.embedding_config.model_name, EMBEDDING_MODEL)
        self.assertEqual(resources.embedding_config.vector_size, EMBEDDING_DIMENSION)
        self.assertIs(load_embedding.call_args.args[0], resources.embedding_config)
        self.assertEqual(resources.qdrant_config.collection_name, "api_chunks_v3")
        self.assertEqual(resources.qdrant_config.vector_size, EMBEDDING_DIMENSION)
        self.assertEqual(resources.qdrant_config.embedding_model, resources.embedding_config.model_name)
        open_store.assert_called_once_with(resources.qdrant_config)

    def test_health_reports_local_generation_server_availability(self) -> None:
        class FakeResponse:
            def raise_for_status(self) -> None:
                return None

        class FakeAsyncClient:
            def __init__(self, **kwargs):
                self.timeout = kwargs.get("timeout")

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return None

            async def get(self, url: str):
                self_url = url
                if "127.0.0.1:9931/v1/models" not in self_url:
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

    def test_upload_saves_pdf_and_returns_pipeline_statistics(self) -> None:
        result = IngestionResult(
            source="/managed/one/test.pdf",
            filename="test.pdf",
            page_count=8,
            empty_page_count=1,
            chunk_count=12,
            upserted_point_count=12,
            extraction_method_counts={"ocr": 8},
        )
        with patch("neprag.api.ingest_pdf", return_value=result) as ingest:
            response = self.client.post(
                "/documents/upload",
                files={"file": ("../test.pdf", b"%PDF-1.7\ncontent", "application/pdf")},
            )
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["chunk_count"], 12)
        ingest.assert_called_once()
        saved_path = Path(ingest.call_args.args[0])
        self.assertTrue(saved_path.is_file())
        self.assertEqual(saved_path.parent.parent, self.api_settings.upload_dir)
        self.assertEqual(saved_path.name, "test.pdf")

    def test_rejects_non_pdf_extension_and_invalid_pdf_signature(self) -> None:
        extension = self.client.post(
            "/documents/upload", files={"file": ("document.txt", b"%PDF-1.7", "text/plain")}
        )
        signature = self.client.post(
            "/documents/upload", files={"file": ("document.pdf", b"not a pdf", "application/pdf")}
        )
        self.assertEqual(extension.status_code, 415)
        self.assertEqual(signature.status_code, 415)

    def test_rejects_oversized_upload(self) -> None:
        settings = ApiSettings(
            upload_dir=Path(self.temp_dir.name) / "small-limit",
            max_upload_bytes=8,
            cors_origins=self.api_settings.cors_origins,
        )
        app = create_app(settings=settings, resources_factory=lambda: self.app_resources)
        with TestClient(app) as client:
            response = client.post(
                "/documents/upload",
                files={"file": ("large.pdf", b"%PDF-1.7" + b"1234", "application/pdf")},
            )
        self.assertEqual(response.status_code, 413)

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
            side_effect=GenerationConnectionError("private llama.cpp details"),
        ):
            unavailable = self.client.post("/chat", json={"question": "hello"})
        self.assertEqual(unavailable.status_code, 503)
        self.assertNotIn("private llama.cpp details", unavailable.text)

    def test_document_listing_groups_available_qdrant_metadata(self) -> None:
        point1 = SimpleNamespace(
            payload={"metadata": {"document_id": "doc", "source": "/books/a.pdf", "source_filename": "a.pdf", "page": 1}}
        )
        point2 = SimpleNamespace(
            payload={"metadata": {"document_id": "doc", "source": "/books/a.pdf", "source_filename": "a.pdf", "page": 3}}
        )
        self.fake_qdrant.scroll.return_value = ([point1, point2], None)
        response = self.client.get("/documents")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["count"], 1)
        document = response.json()["documents"][0]
        self.assertEqual(document["chunk_count"], 2)
        self.assertEqual(document["indexed_page_count"], 2)
        self.assertEqual(document["source"], "/books/a.pdf")

    def test_uploaded_pdf_can_be_restored_and_deleted(self) -> None:
        upload_dir = self.api_settings.upload_dir / "upload-id"
        upload_dir.mkdir(parents=True)
        pdf_path = upload_dir / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.7\ncontent")
        point = SimpleNamespace(
            payload={"metadata": {"document_id": "doc-1", "source": str(pdf_path)}}
        )
        self.fake_qdrant.scroll.return_value = ([point], None)

        preview = self.client.get("/documents/doc-1/pdf")
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(preview.content, b"%PDF-1.7\ncontent")

        deleted = self.client.delete("/documents/doc-1")
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(deleted.json(), {"deleted": True, "document_id": "doc-1"})
        self.fake_qdrant.delete.assert_called_once()
        self.assertFalse(pdf_path.exists())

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
        self.assertIn("/documents/upload", schema.json()["paths"])
        self.assertIn("/chat", schema.json()["paths"])


if __name__ == "__main__":
    unittest.main()
