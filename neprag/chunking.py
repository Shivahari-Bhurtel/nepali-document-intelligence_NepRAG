"""Split preprocessed page Documents into citation-safe text chunks."""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass(frozen=True)
class ChunkingConfig:
    """Character-based chunk settings; tune these with retrieval experiments."""

    chunk_size: int = 800
    chunk_overlap: int = 120

    def __post_init__(self) -> None:
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be at least 1")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")


_NEPALI_ENGLISH_SEPARATORS = [
    "\n\n",
    "\n",
    "।",
    "॥",
    "? ",
    "! ",
    ". ",
    "; ",
    ": ",
    ", ",
    " ",
    "",
]


def _make_splitter(config: ChunkingConfig) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        length_function=len,
        separators=_NEPALI_ENGLISH_SEPARATORS,
        keep_separator="end",
        add_start_index=True,
        strip_whitespace=True,
    )


def chunk_documents(
    documents: Iterable[Document],
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[Document]:
    """Split each input page independently and preserve its citation metadata.

    Chunk sizes and overlap are character counts, not model tokens. Empty
    pages produce no chunks. Returned chunk indices are deterministic for the
    given input order; ``page_chunk_index`` starts over on each source page.
    """
    config = ChunkingConfig(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    splitter = _make_splitter(config)
    chunks: list[Document] = []

    for source_document in documents:
        if not isinstance(source_document, Document):
            raise TypeError("chunk_documents expects LangChain Document objects")
        if not source_document.page_content.strip():
            continue

        page_chunks = splitter.create_documents(
            [source_document.page_content],
            metadatas=[deepcopy(source_document.metadata)],
        )
        for page_chunk_index, chunk in enumerate(page_chunks):
            metadata = deepcopy(chunk.metadata)
            start_index = metadata.pop("start_index", None)
            metadata["chunk_index"] = len(chunks)
            metadata["page_chunk_index"] = page_chunk_index
            metadata["chunk_start_index"] = start_index
            metadata["chunk_size"] = config.chunk_size
            metadata["chunk_overlap"] = config.chunk_overlap
            chunks.append(
                Document(
                    id=chunk.id,
                    page_content=chunk.page_content,
                    metadata=metadata,
                )
            )
    return chunks
