"""Generate dense vectors for NepRAG LangChain Document chunks."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings


DEFAULT_BATCH_SIZE = 8


@dataclass(frozen=True)
class EmbeddingConfig:
    """Central configuration for local BGE-M3 dense embeddings."""

    model_name: str = "BAAI/bge-m3"
    batch_size: int = DEFAULT_BATCH_SIZE
    device: str = "auto"
    normalize_embeddings: bool = True

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("model_name must not be empty")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if self.device not in {"auto", "mps", "cpu"}:
            raise ValueError("device must be 'auto', 'mps', or 'cpu'")


def _select_device(requested: str) -> str:
    if requested != "auto":
        if requested == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available in this PyTorch environment")
        return requested
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_embedding_model(
    config: EmbeddingConfig | None = None,
) -> HuggingFaceEmbeddings:
    """Load BGE-M3 through LangChain's Hugging Face integration.

    The first call downloads the model files from Hugging Face if they are not
    already cached locally.
    """
    settings = config or EmbeddingConfig()
    return HuggingFaceEmbeddings(
        model_name=settings.model_name,
        model_kwargs={"device": _select_device(settings.device)},
        encode_kwargs={
            "batch_size": settings.batch_size,
            "normalize_embeddings": settings.normalize_embeddings,
        },
    )


def embed_chunks(
    chunks: Sequence[Document],
    embedding_model: Embeddings,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[list[float]]:
    """Embed chunk text in bounded batches and validate dense vector output."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if any(not isinstance(chunk, Document) for chunk in chunks):
        raise TypeError("embed_chunks expects LangChain Document objects")
    if any(not chunk.page_content.strip() for chunk in chunks):
        raise ValueError("Chunks must contain non-empty text")

    vectors: list[list[float]] = []
    for start in range(0, len(chunks), batch_size):
        batch_texts = [
            chunk.page_content for chunk in chunks[start : start + batch_size]
        ]
        vectors.extend(embedding_model.embed_documents(batch_texts))

    if len(vectors) != len(chunks):
        raise RuntimeError(
            f"Embedding count mismatch: got {len(vectors)} vectors for {len(chunks)} chunks"
        )

    dimensions = {len(vector) for vector in vectors}
    if len(dimensions) > 1:
        raise RuntimeError(f"Embedding dimensions are inconsistent: {sorted(dimensions)}")
    if any(not math.isfinite(value) for vector in vectors for value in vector):
        raise RuntimeError("Embedding output contains a non-finite value")
    return vectors
