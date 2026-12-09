"""Generate Nepali dense vectors with LangChain's Hugging Face integration."""

from __future__ import annotations

import math
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings


DEFAULT_BATCH_SIZE = 8
EMBEDDING_MODEL = "premmm/nepali-embedder-v1"
EMBEDDING_DIMENSION = 768
MAX_SEQUENCE_LENGTH = 256
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EmbeddingConfig:
    """Settings for the application's only supported embedding model."""

    batch_size: int = DEFAULT_BATCH_SIZE
    device: str = "auto"
    normalize_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if self.device not in {"auto", "cuda", "cpu"}:
            raise ValueError("device must be 'auto', 'cuda', or 'cpu'")

    @property
    def model_name(self) -> str:
        return EMBEDDING_MODEL

    @property
    def vector_size(self) -> int:
        return EMBEDDING_DIMENSION

    @property
    def max_sequence_length(self) -> int:
        return MAX_SEQUENCE_LENGTH

    @classmethod
    def from_env(cls) -> EmbeddingConfig:
        """Read runtime device and batch preferences; model and dimensions are fixed."""
        device = os.getenv("NEPRAG_EMBEDDING_DEVICE", "auto").strip()
        raw_batch_size = os.getenv(
            "NEPRAG_EMBEDDING_BATCH_SIZE", str(DEFAULT_BATCH_SIZE)
        ).strip()
        try:
            batch_size = int(raw_batch_size)
        except ValueError as error:
            raise ValueError("NEPRAG_EMBEDDING_BATCH_SIZE must be an integer") from error
        return cls(device=device, batch_size=batch_size)


def _select_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    cuda_available = torch.cuda.is_available()
    if requested == "cuda":
        if not cuda_available:
            raise RuntimeError("CUDA was requested but is not available in this PyTorch environment")
        return "cuda"
    return "cuda" if cuda_available else "cpu"


def load_embedding_model(
    config: EmbeddingConfig | None = None,
) -> HuggingFaceEmbeddings:
    """Load the Nepali embedder through LangChain's Hugging Face integration."""
    settings = config or EmbeddingConfig.from_env()
    embeddings = HuggingFaceEmbeddings(
        model_name=settings.model_name,
        model_kwargs={"device": _select_device(settings.device)},
        encode_kwargs={
            "batch_size": settings.batch_size,
            "normalize_embeddings": settings.normalize_embeddings,
        },
    )
    # langchain-huggingface stores its SentenceTransformer as ``_client`` in
    # current releases. Keep the public ``client`` fallback for older releases
    # and lightweight integrations used by downstream callers.
    sentence_transformer = _get_sentence_transformer(embeddings)
    sentence_transformer.max_seq_length = settings.max_sequence_length
    return embeddings


def _get_sentence_transformer(embedding_model: Any) -> Any:
    """Resolve LangChain HuggingFaceEmbeddings' wrapped model across versions."""
    client = getattr(embedding_model, "_client", None)
    if client is None:
        client = getattr(embedding_model, "client", None)
    if client is None:
        raise TypeError("The configured Hugging Face embedder exposes no model client")
    return client


def get_embedding_tokenizer(embedding_model: Any) -> Any:
    """Return the already-loaded SentenceTransformer tokenizer.

    The loaded model owns the tokenizer used during `embed_documents` and
    `embed_query`; this accessor avoids loading a second tokenizer instance.
    """
    client = _get_sentence_transformer(embedding_model)
    tokenizer = getattr(client, "tokenizer", None)
    if tokenizer is not None:
        return tokenizer

    first_module = getattr(client, "_first_module", None)
    if callable(first_module):
        tokenizer = getattr(first_module(), "tokenizer", None)
        if tokenizer is not None:
            return tokenizer

    modules = getattr(client, "_modules", {})
    if isinstance(modules, dict):
        for module in modules.values():
            tokenizer = getattr(module, "tokenizer", None)
            if tokenizer is not None:
                return tokenizer

    raise TypeError(
        "The configured embedding model does not expose its loaded tokenizer"
    )


def embed_chunks(
    chunks: Sequence[Document],
    embedding_model: Embeddings,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    expected_dimension: int = EMBEDDING_DIMENSION,
) -> list[list[float]]:
    """Embed preprocessed page chunks in batches and validate 768-D output."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if expected_dimension != EMBEDDING_DIMENSION:
        raise ValueError(f"expected_dimension must be {EMBEDDING_DIMENSION}")
    if any(not isinstance(chunk, Document) for chunk in chunks):
        raise TypeError("embed_chunks expects LangChain Document objects")
    if any(not chunk.page_content.strip() for chunk in chunks):
        raise ValueError("Chunks must contain non-empty text")

    vectors: list[list[float]] = []
    for start in range(0, len(chunks), batch_size):
        batch_texts = [chunk.page_content for chunk in chunks[start : start + batch_size]]
        vectors.extend(_embed_batch_with_oom_recovery(embedding_model, batch_texts))

    if len(vectors) != len(chunks):
        raise RuntimeError(
            f"Embedding count mismatch: got {len(vectors)} vectors for {len(chunks)} chunks"
        )

    dimensions = {len(vector) for vector in vectors}
    if len(dimensions) > 1:
        raise RuntimeError(f"Embedding dimensions are inconsistent: {sorted(dimensions)}")
    if dimensions and dimensions != {expected_dimension}:
        raise RuntimeError(
            f"Embedding dimension mismatch: got {sorted(dimensions)}, expected {expected_dimension}"
        )
    if any(not math.isfinite(value) for vector in vectors for value in vector):
        raise RuntimeError("Embedding output contains a non-finite value")
    return vectors


def _is_cuda_out_of_memory(error: BaseException) -> bool:
    cuda_oom = getattr(torch.cuda, "OutOfMemoryError", ())
    if cuda_oom and isinstance(error, cuda_oom):
        return True
    return isinstance(error, RuntimeError) and "cuda out of memory" in str(error).lower()


def _embedding_client_is_on_cuda(embedding_model: Embeddings) -> bool:
    client = _get_sentence_transformer(embedding_model)
    device = getattr(client, "device", None)
    return str(device).startswith("cuda")


def _embed_batch_with_oom_recovery(
    embedding_model: Embeddings,
    texts: list[str],
) -> list[list[float]]:
    try:
        return embedding_model.embed_documents(texts)
    except Exception as error:
        if not _is_cuda_out_of_memory(error):
            raise

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if len(texts) > 1:
            smaller_batch_size = max(1, len(texts) // 2)
            logger.warning(
                "CUDA ran out of memory while embedding %d chunks; retrying in batches of %d",
                len(texts),
                smaller_batch_size,
            )
            split = len(texts) // 2
            return _embed_batch_with_oom_recovery(
                embedding_model, texts[:split]
            ) + _embed_batch_with_oom_recovery(embedding_model, texts[split:])

        client = _get_sentence_transformer(embedding_model)
        move_to = getattr(client, "to", None)
        if _embedding_client_is_on_cuda(embedding_model) and callable(move_to):
            logger.warning("CUDA ran out of memory for one chunk; retrying on CPU")
            move_to("cpu")
            return embedding_model.embed_documents(texts)
        raise
