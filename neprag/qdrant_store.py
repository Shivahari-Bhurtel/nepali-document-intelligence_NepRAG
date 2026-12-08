"""Persistent local storage for precomputed NepRAG chunk embeddings."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from qdrant_client import QdrantClient, models


_POINT_NAMESPACE = uuid.UUID("d95145aa-38b5-4cd3-a615-f4d3dd54b44c")


@dataclass(frozen=True)
class QdrantConfig:
    """Settings for NepRAG's local persistent vector collection."""

    storage_path: Path = Path(__file__).resolve().parent.parent / "data" / "qdrant"
    collection_name: str = "neprag_chunks"
    vector_size: int = 1024
    batch_size: int = 64

    def __post_init__(self) -> None:
        if not self.collection_name.strip():
            raise ValueError("collection_name must not be empty")
        if self.vector_size < 1 or self.batch_size < 1:
            raise ValueError("vector_size and batch_size must be positive")


def document_identity(pdf_path: str | Path) -> str:
    """Return a content identity, so equal names do not imply equal documents."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF does not exist: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as pdf_file:
        for block in iter(lambda: pdf_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_value(value: Any) -> Any:
    """Convert common metadata values to Qdrant JSON payload values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_value(item) for item in value]
    return str(value)


def _point_id(doc_id: str, chunk: Document) -> str:
    metadata = chunk.metadata
    stable_chunk_identity = {
        "document_id": doc_id,
        "page": metadata.get("page"),
        "page_chunk_index": metadata.get("page_chunk_index"),
        "chunk_start_index": metadata.get("chunk_start_index"),
        "text_sha256": hashlib.sha256(chunk.page_content.encode("utf-8")).hexdigest(),
    }
    return str(uuid.uuid5(_POINT_NAMESPACE, json.dumps(stable_chunk_identity, sort_keys=True)))


def open_qdrant(config: QdrantConfig | None = None) -> QdrantClient:
    """Open local storage and create the configured collection when needed."""
    settings = config or QdrantConfig()
    settings.storage_path.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(settings.storage_path))
    if not client.collection_exists(settings.collection_name):
        client.create_collection(
            collection_name=settings.collection_name,
            vectors_config=models.VectorParams(
                size=settings.vector_size,
                distance=models.Distance.COSINE,
            ),
        )
    collection = client.get_collection(settings.collection_name)
    vectors = collection.config.params.vectors
    if not isinstance(vectors, models.VectorParams):
        client.close()
        raise ValueError("Collection must use a single dense vector configuration")
    if vectors.size != settings.vector_size or vectors.distance != models.Distance.COSINE:
        client.close()
        raise ValueError(
            f"Collection config mismatch: expected {settings.vector_size}-dimensional cosine vectors"
        )
    return client


def insert_embedded_chunks(
    client: QdrantClient,
    chunks: Sequence[Document],
    vectors: Sequence[Sequence[float]],
    pdf_path: str | Path,
    *,
    config: QdrantConfig | None = None,
    document_id: str | None = None,
) -> list[str]:
    """Upsert precomputed vectors with LangChain-compatible Document payloads."""
    settings = config or QdrantConfig()
    if len(chunks) != len(vectors):
        raise ValueError(f"Got {len(chunks)} chunks and {len(vectors)} vectors")
    doc_id = document_id if document_id is not None else document_identity(pdf_path)
    points: list[models.PointStruct] = []
    point_ids: list[str] = []
    for chunk, vector in zip(chunks, vectors, strict=True):
        if not isinstance(chunk, Document):
            raise TypeError("chunks must contain LangChain Document objects")
        if len(vector) != settings.vector_size:
            raise ValueError(f"Expected {settings.vector_size}-dimensional vectors")
        if any(not math.isfinite(value) for value in vector):
            raise ValueError("Vectors must contain only finite values")
        if not chunk.page_content.strip():
            raise ValueError("Cannot store an empty chunk")
        point_id = _point_id(doc_id, chunk)
        metadata = {**chunk.metadata, "document_id": doc_id}
        points.append(
            models.PointStruct(
                id=point_id,
                vector=list(vector),
                payload={"page_content": chunk.page_content, "metadata": _json_value(metadata)},
            )
        )
        point_ids.append(point_id)
    for start in range(0, len(points), settings.batch_size):
        client.upsert(
            collection_name=settings.collection_name,
            points=points[start : start + settings.batch_size],
            wait=True,
        )
    return point_ids


def collection_info(
    client: QdrantClient, config: QdrantConfig | None = None
) -> models.CollectionInfo:
    return client.get_collection((config or QdrantConfig()).collection_name)


def count_points(client: QdrantClient, config: QdrantConfig | None = None) -> int:
    result = client.count(
        collection_name=(config or QdrantConfig()).collection_name,
        exact=True,
    )
    return result.count


def get_point(
    client: QdrantClient, point_id: str, config: QdrantConfig | None = None
) -> models.Record | None:
    result = client.retrieve(
        collection_name=(config or QdrantConfig()).collection_name,
        ids=[point_id],
        with_payload=True,
        with_vectors=True,
    )
    return result[0] if result else None


def delete_document(
    client: QdrantClient, pdf_path: str | Path, config: QdrantConfig | None = None
) -> None:
    """Delete every point for the exact PDF content identity."""
    settings = config or QdrantConfig()
    doc_id = document_identity(pdf_path)
    client.delete(
        collection_name=settings.collection_name,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="metadata.document_id", match=models.MatchValue(value=doc_id)
                    )
                ]
            )
        ),
        wait=True,
    )
