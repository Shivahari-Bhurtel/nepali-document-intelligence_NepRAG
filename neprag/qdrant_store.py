"""Persistent local storage for precomputed NepRAG chunk embeddings."""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

from neprag.embedding import EMBEDDING_DIMENSION, EMBEDDING_MODEL


_POINT_NAMESPACE = uuid.UUID("d95145aa-38b5-4cd3-a615-f4d3dd54b44c")
LEGACY_BGE_COLLECTION_NAME = "neprag_chunks"


@dataclass(frozen=True)
class QdrantConfig:
    """Settings for NepRAG's local persistent vector collection."""

    storage_path: Path = Path(__file__).resolve().parent.parent / "data" / "qdrant"
    collection_name: str = ""
    vector_size: int = EMBEDDING_DIMENSION
    batch_size: int = 64
    collection_version: str = "v1"

    def __post_init__(self) -> None:
        if not self.collection_name:
            object.__setattr__(
                self,
                "collection_name",
                f"neprag_chunks_nepali_{self.collection_version}",
            )
        if not self.collection_name.strip():
            raise ValueError("collection_name must not be empty")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not self.embedding_model.strip():
            raise ValueError("embedding_model must not be empty")
        if not self.collection_version.strip():
            raise ValueError("collection_version must not be empty")
        if self.collection_name == LEGACY_BGE_COLLECTION_NAME:
            raise ValueError(
                f"{LEGACY_BGE_COLLECTION_NAME!r} is retained as a backup and cannot be used"
            )
        if self.vector_size != EMBEDDING_DIMENSION:
            raise ValueError(f"Nepali embedding collections must use {EMBEDDING_DIMENSION} dimensions")

    @classmethod
    def from_env(cls) -> QdrantConfig:
        """Resolve the fixed-model collection name/version from environment."""
        base_name = os.getenv("NEPRAG_QDRANT_COLLECTION", "neprag_chunks_nepali").strip()
        version = os.getenv("NEPRAG_QDRANT_COLLECTION_VERSION", "v1").strip()
        if not base_name:
            raise ValueError("NEPRAG_QDRANT_COLLECTION must not be empty")
        return cls(
            collection_name=f"{base_name}_{version}",
            vector_size=EMBEDDING_DIMENSION,
            collection_version=version,
        )

    @property
    def embedding_model(self) -> str:
        return EMBEDDING_MODEL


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


def chunk_point_ids(document_id: str, chunks: Sequence[Document]) -> list[str]:
    """Return the deterministic Qdrant IDs for a document's chunks."""
    return [_point_id(document_id, chunk) for chunk in chunks]


def existing_chunk_vectors(
    client: QdrantClient,
    chunks: Sequence[Document],
    point_ids: Sequence[str],
    config: QdrantConfig | None = None,
    *,
    batch_size: int = 128,
) -> dict[str, list[float]]:
    """Return valid vectors for unchanged deterministic chunk IDs.

    Payload text is checked before reuse. This allows correction-driven document
    rebuilds to embed only changed chunks while refreshing metadata on all
    points. Missing, mismatched, malformed, or non-finite vectors are omitted.
    """
    settings = config or QdrantConfig()
    if len(chunks) != len(point_ids):
        raise ValueError("chunks and point_ids must have the same length")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    reusable: dict[str, list[float]] = {}
    for start in range(0, len(point_ids), batch_size):
        requested = list(point_ids[start : start + batch_size])
        records = client.retrieve(
            collection_name=settings.collection_name,
            ids=requested,
            with_payload=True,
            with_vectors=True,
        )
        by_id = {str(record.id): record for record in records}
        for relative_index, point_id in enumerate(requested):
            record = by_id.get(str(point_id))
            if record is None or not isinstance(record.vector, list):
                continue
            chunk = chunks[start + relative_index]
            payload = record.payload or {}
            vector = record.vector
            if (
                payload.get("page_content") != chunk.page_content
                or len(vector) != settings.vector_size
                or any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in vector)
            ):
                continue
            norm = math.sqrt(sum(float(value) ** 2 for value in vector))
            if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1e-4):
                continue
            reusable[str(point_id)] = [float(value) for value in vector]
    return reusable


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
        point_ids.append(_point_id(doc_id, chunk))
    for start in range(0, len(chunks), settings.batch_size):
        stop = min(start + settings.batch_size, len(chunks))
        points = []
        for index in range(start, stop):
            chunk = chunks[index]
            metadata = {**chunk.metadata, "document_id": doc_id}
            points.append(
                models.PointStruct(
                    id=point_ids[index],
                    vector=list(vectors[index]),
                    payload={
                        "page_content": chunk.page_content,
                        "metadata": _json_value(metadata),
                    },
                )
            )
        client.upsert(
            collection_name=settings.collection_name,
            points=points,
            wait=True,
        )
    return point_ids


def point_ids_exist(
    client: QdrantClient,
    point_ids: Sequence[str],
    config: QdrantConfig | None = None,
    *,
    batch_size: int = 256,
) -> bool:
    """Check that every deterministic document point still exists in Qdrant."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    settings = config or QdrantConfig()
    for start in range(0, len(point_ids), batch_size):
        requested = point_ids[start : start + batch_size]
        records = client.retrieve(
            collection_name=settings.collection_name,
            ids=list(requested),
            with_payload=False,
            with_vectors=False,
        )
        if {str(record.id) for record in records} != {str(point_id) for point_id in requested}:
            return False
    return True


def verify_indexed_chunks(
    client: QdrantClient,
    chunks: Sequence[Document],
    point_ids: Sequence[str],
    document_id: str,
    config: QdrantConfig | None = None,
    *,
    batch_size: int = 128,
    norm_tolerance: float = 1e-4,
) -> None:
    """Read back and validate every chunk before any stale-point cleanup.

    Validates the deterministic ID, full expected payload/metadata, vector
    dimension, finite values, and normalized vector norm. Raises immediately on
    the first mismatch so callers can retain stale points and retry safely.
    """
    settings = config or QdrantConfig()
    if len(chunks) != len(point_ids):
        raise ValueError("chunks and point_ids must have the same length")
    if not document_id.strip():
        raise ValueError("document_id must not be empty")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if norm_tolerance <= 0:
        raise ValueError("norm_tolerance must be positive")

    expected_ids = chunk_point_ids(document_id, chunks)
    if [str(point_id) for point_id in point_ids] != expected_ids:
        raise ValueError("point_ids do not match the deterministic chunk IDs")

    for start in range(0, len(point_ids), batch_size):
        requested = list(point_ids[start : start + batch_size])
        records = client.retrieve(
            collection_name=settings.collection_name,
            ids=requested,
            with_payload=True,
            with_vectors=True,
        )
        by_id = {str(record.id): record for record in records}
        for relative_index, point_id in enumerate(requested):
            index = start + relative_index
            chunk = chunks[index]
            record = by_id.get(str(point_id))
            if record is None:
                raise RuntimeError(f"Qdrant replacement point is missing: {point_id}")
            expected_metadata = _json_value(
                {**chunk.metadata, "document_id": document_id}
            )
            payload = record.payload or {}
            if payload.get("page_content") != chunk.page_content:
                raise RuntimeError(f"Qdrant replacement text mismatch: {point_id}")
            if payload.get("metadata") != expected_metadata:
                raise RuntimeError(f"Qdrant replacement metadata mismatch: {point_id}")
            vector = record.vector
            if not isinstance(vector, list) or len(vector) != settings.vector_size:
                raise RuntimeError(f"Qdrant replacement vector dimension mismatch: {point_id}")
            if any(
                not isinstance(value, (int, float)) or not math.isfinite(value)
                for value in vector
            ):
                raise RuntimeError(f"Qdrant replacement vector is non-finite: {point_id}")
            norm = math.sqrt(sum(float(value) ** 2 for value in vector))
            if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=norm_tolerance):
                raise RuntimeError(
                    f"Qdrant replacement vector is not normalized: {point_id} (norm={norm})"
                )


def remove_stale_document_points(
    client: QdrantClient,
    document_id: str,
    current_point_ids: Sequence[str],
    config: QdrantConfig | None = None,
    *,
    batch_size: int = 256,
) -> int:
    """Remove superseded points for one document after its replacement upsert.

    This is intentionally scoped by the content SHA-256 stored in the point
    metadata. Callers must finish all replacement upserts first, so an embedding
    or upsert failure leaves the existing indexed points in place.
    """
    if not document_id.strip():
        raise ValueError("document_id must not be empty")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    settings = config or QdrantConfig()
    keep = {str(point_id) for point_id in current_point_ids}
    stale: list[str] = []
    offset: Any = None
    while True:
        points, offset = client.scroll(
            collection_name=settings.collection_name,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="metadata.document_id",
                        match=models.MatchValue(value=document_id),
                    )
                ]
            ),
            limit=batch_size,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        stale.extend(str(point.id) for point in points if str(point.id) not in keep)
        if offset is None:
            break

    for start in range(0, len(stale), batch_size):
        client.delete(
            collection_name=settings.collection_name,
            points_selector=models.PointIdsList(points=stale[start : start + batch_size]),
            wait=True,
        )
    return len(stale)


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
