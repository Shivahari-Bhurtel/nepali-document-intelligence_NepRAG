"""FastAPI application exposing NepRAG's existing RAG pipeline."""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator
from qdrant_client import models
from starlette.concurrency import run_in_threadpool

from neprag.embedding import EmbeddingConfig, load_embedding_model
from neprag.generation import (
    GenerationConfig,
    GenerationConnectionError,
    GenerationError,
    GenerationTimeoutError,
    ModelNotFoundError,
)
from neprag.performance import log_performance
from neprag.pipeline import QuestionAnswerResult, answer_question
from neprag.qdrant_store import QdrantConfig, open_qdrant
from neprag.corpus import SUPPORTED_BOOK_DOCUMENT_IDS, SUPPORTED_BOOK_FILENAMES
from neprag.retrieval import build_sparse_retrieval_index


logger = logging.getLogger(__name__)
_RAW_PDF_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


class HealthResponse(BaseModel):
    status: str
    generation_status: str
    # Kept temporarily for clients that used the former health response field.
    ollama_status: str


class IndexedDocument(BaseModel):
    document_id: str | None
    source: str | None
    filename: str | None
    chunk_count: int
    indexed_page_count: int


class DocumentsResponse(BaseModel):
    documents: list[IndexedDocument]
    count: int


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=10_000)
    source: str | None = Field(default=None, max_length=4096)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must contain non-whitespace text")
        return value

    @field_validator("source")
    @classmethod
    def source_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("source must be omitted or contain non-whitespace text")
        return value


class CitationResponse(BaseModel):
    reference_id: int
    source: str | None
    source_filename: str | None
    physical_page: int | None
    printed_page: str | None
    chunk_index: int | None
    extraction_method: str | None
    extraction_quality: str | None
    review_required: bool | None
    quality_flags: list[str]
    score: float | None


class ChatResponse(BaseModel):
    question: str
    answer: str
    citations: list[CitationResponse]
    source_references: list[CitationResponse]
    retrieval_metadata: dict[str, Any]
    model_name: str
    response_metadata: dict[str, Any]


@dataclass
class AppResources:
    embedding_model: Any
    qdrant_client: Any
    qdrant_config: QdrantConfig
    generation_config: GenerationConfig
    operation_lock: Any
    embedding_config: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    sparse_index: Any | None = None


@dataclass(frozen=True)
class ApiSettings:
    cors_origins: tuple[str, ...]

    @classmethod
    def from_env(cls) -> ApiSettings:
        origins = tuple(
            origin.strip()
            for origin in os.getenv(
                "NEPRAG_CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
            ).split(",")
            if origin.strip()
        )
        return cls(cors_origins=origins)


def _load_resources() -> AppResources:
    """Load heavyweight/shared resources once at application startup."""
    embedding_config = EmbeddingConfig.from_env()
    qdrant_config = QdrantConfig.from_env()
    generation_config = GenerationConfig.from_env()
    embedding_model = load_embedding_model(embedding_config)
    qdrant_client = open_qdrant(qdrant_config)
    sparse_index = build_sparse_retrieval_index(qdrant_client, qdrant_config)
    return AppResources(
        embedding_model=embedding_model,
        qdrant_client=qdrant_client,
        qdrant_config=qdrant_config,
        generation_config=generation_config,
        operation_lock=threading.BoundedSemaphore(generation_config.concurrency_limit),
        embedding_config=embedding_config,
        sparse_index=sparse_index,
    )


def _serialize_reference(reference: Any) -> CitationResponse:
    return CitationResponse(
        reference_id=reference.reference_id,
        source=reference.source,
        source_filename=reference.source_filename,
        physical_page=reference.physical_page,
        printed_page=reference.printed_page,
        chunk_index=reference.chunk_index,
        extraction_method=reference.extraction_method,
        extraction_quality=reference.extraction_quality,
        review_required=reference.review_required,
        quality_flags=list(reference.quality_flags or []),
        score=reference.score,
    )


def _list_documents(resources: AppResources) -> list[IndexedDocument]:
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    offset: Any = None
    while True:
        points, next_offset = resources.qdrant_client.scroll(
            collection_name=resources.qdrant_config.collection_name,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            metadata = payload.get("metadata") or {}
            filename = metadata.get("source_filename") or Path(
                str(metadata.get("source", ""))
            ).name
            if filename not in SUPPORTED_BOOK_FILENAMES:
                continue
            document_id = metadata.get("document_id")
            if document_id not in SUPPORTED_BOOK_DOCUMENT_IDS:
                continue
            source = metadata.get("source")
            # Without either stored identity, a point cannot safely be assigned
            # to a document, so omit it rather than inventing a grouping.
            if not document_id and not source:
                continue
            key = ("id", str(document_id)) if document_id else ("source", str(source))
            record = groups.setdefault(
                key,
                {
                    "document_id": str(document_id) if document_id else None,
                    "source": str(source) if source else None,
                    "filename": filename,
                    "chunk_count": 0,
                    "pages": set(),
                },
            )
            record["chunk_count"] += 1
            page = metadata.get("page")
            if isinstance(page, int) and not isinstance(page, bool) and page > 0:
                record["pages"].add(page)
        if next_offset is None:
            break
        offset = next_offset

    return [
        IndexedDocument(
            document_id=item["document_id"],
            source=item["source"],
            filename=item["filename"],
            chunk_count=item["chunk_count"],
            indexed_page_count=len(item["pages"]),
        )
        for item in sorted(groups.values(), key=lambda value: (value["filename"] or "").casefold())
    ]


def create_app(
    *,
    settings: ApiSettings | None = None,
    resources_factory: Callable[[], AppResources] | None = None,
) -> FastAPI:
    """Create the API app; injectable resources keep endpoint tests offline."""
    api_settings = settings or ApiSettings.from_env()
    factory = resources_factory or _load_resources

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        resources = await run_in_threadpool(factory)
        application.state.resources = resources
        try:
            yield
        finally:
            close = getattr(resources.qdrant_client, "close", None)
            if callable(close):
                await run_in_threadpool(close)

    application = FastAPI(
        title="NepRAG API",
        description="HTTP interface for NepRAG document ingestion and citation-grounded question answering.",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(api_settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )
    application.state.api_settings = api_settings

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    async def health(request: Request) -> HealthResponse:
        resources: AppResources = request.app.state.resources
        config = resources.generation_config
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                response = await client.get(f"{config.base_url.rstrip('/')}/api/tags")
                response.raise_for_status()
            body = response.json()
            models = body.get("models") if isinstance(body, dict) else None
            installed = {
                str(value)
                for model in models or []
                if isinstance(model, dict)
                for value in (model.get("name"), model.get("model"))
                if isinstance(value, str)
            }
            ollama_state = "available"
            generation_state = (
                "available" if config.model_name in installed else "model_missing"
            )
        except Exception:
            ollama_state = "unavailable"
            generation_state = "unavailable"
        return HealthResponse(
            status="ok",
            generation_status=generation_state,
            ollama_status=ollama_state,
        )

    @application.get("/documents", response_model=DocumentsResponse, tags=["documents"])
    async def list_indexed_documents(request: Request) -> DocumentsResponse:
        resources: AppResources = request.app.state.resources
        try:
            documents = await run_in_threadpool(_run_locked, resources, _list_documents, resources)
        except Exception as error:
            logger.error("Document listing failed (%s)", type(error).__name__)
            raise HTTPException(status_code=503, detail="Indexed documents are unavailable.") from error
        return DocumentsResponse(documents=documents, count=len(documents))

    def find_document_source(resources: AppResources, document_id: str) -> str | None:
        points, _ = resources.qdrant_client.scroll(
            collection_name=resources.qdrant_config.collection_name,
            scroll_filter=models.Filter(
                must=[models.FieldCondition(
                    key="metadata.document_id",
                    match=models.MatchValue(value=document_id),
                )]
            ),
            limit=1,
            with_payload=True,
            with_vectors=False,
        )
        if not points:
            return None
        metadata = ((points[0].payload or {}).get("metadata") or {})
        filename = metadata.get("source_filename") or Path(
            str(metadata.get("source", ""))
        ).name
        if (
            document_id not in SUPPORTED_BOOK_DOCUMENT_IDS
            or filename not in SUPPORTED_BOOK_FILENAMES
        ):
            return None
        return metadata.get("source")

    @application.get("/documents/{document_id}/pdf", tags=["documents"])
    async def get_document_pdf(document_id: str, request: Request) -> FileResponse:
        resources: AppResources = request.app.state.resources
        try:
            source = await run_in_threadpool(_run_locked, resources, find_document_source, resources, document_id)
        except Exception as error:
            raise HTTPException(status_code=503, detail="Document lookup failed.") from error
        if not source:
            raise HTTPException(status_code=404, detail="Document not found.")
        path = Path(source).resolve()
        if (
            path.suffix.lower() != ".pdf"
            or not path.is_relative_to(_RAW_PDF_DIR.resolve())
            or not path.is_file()
        ):
            raise HTTPException(status_code=404, detail="Stored PDF is unavailable.")
        return FileResponse(path, media_type="application/pdf", filename=path.name)

    @application.delete("/documents/{document_id}", tags=["documents"])
    async def delete_indexed_document(document_id: str, request: Request) -> dict[str, Any]:
        resources: AppResources = request.app.state.resources
        try:
            source = await run_in_threadpool(_run_locked, resources, find_document_source, resources, document_id)
            if not source:
                raise HTTPException(status_code=404, detail="Document not found.")
            await run_in_threadpool(
                _run_locked,
                resources,
                resources.qdrant_client.delete,
                collection_name=resources.qdrant_config.collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[models.FieldCondition(
                            key="metadata.document_id",
                            match=models.MatchValue(value=document_id),
                        )]
                    )
                ),
                wait=True,
            )
            return {"deleted": True, "document_id": document_id}
        except HTTPException:
            raise
        except Exception as error:
            logger.error("Document deletion failed (%s)", type(error).__name__)
            raise HTTPException(status_code=503, detail="Document could not be deleted.") from error

    @application.post("/chat", response_model=ChatResponse, tags=["chat"])
    async def chat(body: ChatRequest, request: Request) -> ChatResponse:
        resources: AppResources = request.app.state.resources
        request_id = uuid.uuid4().hex
        request_started = time.perf_counter()
        lock_timings: dict[str, float] = {}
        failure_type: str | None = None
        retrieved_document_count = 0
        retrieved_chunk_count = 0
        try:
            result: QuestionAnswerResult = await run_in_threadpool(
                _run_pipeline,
                resources,
                answer_question,
                body.question,
                request_id=request_id,
                lock_timings=lock_timings,
                source=body.source,
            )
            retrieved_document_count = len(
                {
                    item.source
                    for item in result.retrieved_results
                    if item.source is not None
                }
            )
            retrieved_chunk_count = len(result.retrieved_results)
        except ValueError as error:
            failure_type = type(error).__name__
            raise HTTPException(status_code=422, detail="The question or source filter is invalid.") from error
        except (GenerationConnectionError, ModelNotFoundError) as error:
            failure_type = type(error).__name__
            raise HTTPException(status_code=503, detail="The local answer-generation service is unavailable.") from error
        except GenerationTimeoutError as error:
            failure_type = type(error).__name__
            raise HTTPException(status_code=504, detail="Answer generation timed out.") from error
        except GenerationError as error:
            failure_type = type(error).__name__
            raise HTTPException(status_code=502, detail="Answer generation failed.") from error
        except Exception as error:
            failure_type = type(error).__name__
            logger.error(
                "Question answering failed (request_id=%s, error_type=%s)",
                request_id,
                failure_type,
            )
            raise HTTPException(status_code=500, detail="Question answering failed.") from error
        finally:
            log_performance(
                logger,
                "question_answering_api",
                request_id=request_id,
                outcome="failed" if failure_type else "success",
                failure_type=failure_type,
                lock_wait_seconds=lock_timings.get("api_lock_wait_seconds", 0.0),
                lock_hold_seconds=lock_timings.get("api_lock_hold_seconds", 0.0),
                total_question_answering_seconds=time.perf_counter() - request_started,
                retrieved_document_count=retrieved_document_count,
                retrieved_chunk_count=retrieved_chunk_count,
            )
        return ChatResponse(
            question=result.question,
            answer=result.answer,
            citations=[_serialize_reference(item) for item in result.citations_used],
            source_references=[_serialize_reference(item) for item in result.source_references],
            retrieval_metadata=result.retrieval_metadata,
            model_name=result.model_name,
            response_metadata=result.response_metadata,
        )

    return application


def _run_locked(
    resources: AppResources,
    function: Callable[..., Any],
    *args: Any,
    lock_timings: dict[str, float] | None = None,
    **kwargs: Any,
) -> Any:
    waiting_started = time.perf_counter()
    with resources.operation_lock:
        acquired = time.perf_counter()
        if lock_timings is not None:
            lock_timings["api_lock_wait_seconds"] = acquired - waiting_started
        try:
            return function(*args, **kwargs)
        finally:
            if lock_timings is not None:
                lock_timings["api_lock_hold_seconds"] = time.perf_counter() - acquired


def _run_pipeline(
    resources: AppResources,
    function: Callable[..., Any],
    *args: Any,
    request_id: str | None = None,
    lock_timings: dict[str, float] | None = None,
    **kwargs: Any,
) -> Any:
    if function is answer_question and request_id is not None:
        kwargs["request_id"] = request_id
    return _run_locked(
        resources,
        function,
        *args,
        embedding_model=resources.embedding_model,
        embedding_config=resources.embedding_config,
        qdrant_client=resources.qdrant_client,
        qdrant_config=resources.qdrant_config,
        **(
            {
                "generation_config": resources.generation_config,
                "sparse_index": resources.sparse_index,
            }
            if function is answer_question
            else {}
        ),
        lock_timings=lock_timings,
        **kwargs,
    )


app = create_app()
