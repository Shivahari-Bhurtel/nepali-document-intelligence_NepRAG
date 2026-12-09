"""Token-aware, page-isolated splitting for Nepali LangChain Documents."""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter
from typing import Any

from langchain_core.documents import Document

from neprag.embedding import MAX_SEQUENCE_LENGTH


TOKEN_SAFETY_MARGIN = 16
MAX_CHUNK_SIZE = MAX_SEQUENCE_LENGTH - TOKEN_SAFETY_MARGIN
DEFAULT_CHUNK_SIZE = 220
DEFAULT_CHUNK_OVERLAP = 40
_SENTENCE_ENDINGS = frozenset("।॥?!;:.!")
_CLOSING_PUNCTUATION = frozenset("'\"’”»)]}）】")
_NON_WHITESPACE = re.compile(r"\S+")


@dataclass(frozen=True)
class ChunkingConfig:
    """Chunk and overlap budgets measured by the embedding tokenizer."""

    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP

    def __post_init__(self) -> None:
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be at least 1 token")
        if self.chunk_size > MAX_CHUNK_SIZE:
            raise ValueError(
                f"chunk_size must be at most {MAX_CHUNK_SIZE} tokens to stay below the "
                f"{MAX_SEQUENCE_LENGTH}-token model limit"
            )
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

    @classmethod
    def from_env(cls) -> ChunkingConfig:
        """Resolve the default token budget and overlap from the environment."""
        values: dict[str, int] = {}
        for variable, field_name, default in (
            ("NEPRAG_CHUNK_SIZE", "chunk_size", DEFAULT_CHUNK_SIZE),
            ("NEPRAG_CHUNK_OVERLAP", "chunk_overlap", DEFAULT_CHUNK_OVERLAP),
        ):
            raw_value = os.getenv(variable, str(default)).strip()
            try:
                values[field_name] = int(raw_value)
            except ValueError as error:
                raise ValueError(f"{variable} must be an integer") from error
        return cls(**values)


def _encoded_length(tokenizer: Any, text: str) -> int:
    """Count tokens with the same tokenizer used by SentenceTransformer."""
    encode = getattr(tokenizer, "encode", None)
    if callable(encode):
        try:
            return len(encode(text, add_special_tokens=True))
        except TypeError:
            return len(encode(text))

    if callable(tokenizer):
        encoded = tokenizer(text, add_special_tokens=True, truncation=False)
        input_ids = encoded["input_ids"]
        if input_ids and isinstance(input_ids[0], list):
            input_ids = input_ids[0]
        return len(input_ids)

    raise TypeError("tokenizer must expose encode(text) or be callable")


def _sentence_spans(text: str) -> list[tuple[int, int, str]]:
    """Split at paragraph/newline and meaningful sentence punctuation boundaries."""
    spans: list[tuple[int, int, str]] = []
    start = 0
    index = 0
    while index < len(text):
        character = text[index]
        end: int | None = None
        if character == "\n":
            end = index + 1
            while end < len(text) and text[end] == "\n":
                end += 1
        elif character in _SENTENCE_ENDINGS:
            end = index + 1
            while end < len(text) and text[end] in _CLOSING_PUNCTUATION:
                end += 1
            if end >= len(text) or not text[end].isspace():
                end = None
            else:
                while end < len(text) and text[end].isspace():
                    end += 1

        if end is None:
            index += 1
            continue
        if end > start:
            spans.append((start, end, text[start:end]))
        start = end
        index = end

    if start < len(text):
        spans.append((start, len(text), text[start:]))
    return spans


def _word_spans(text: str) -> list[tuple[int, int, str]]:
    """Return whole whitespace-delimited words with their adjacent whitespace."""
    spans: list[tuple[int, int, str]] = []
    cursor = 0
    for match in _NON_WHITESPACE.finditer(text):
        end = match.end()
        while end < len(text) and text[end].isspace():
            end += 1
        spans.append((cursor, end, text[cursor:end]))
        cursor = end
    if cursor < len(text):
        if spans:
            start, _, previous = spans[-1]
            spans[-1] = (start, len(text), previous + text[cursor:])
        else:
            spans.append((0, len(text), text))
    return spans


def _split_oversized_sentence(
    span: tuple[int, int, str],
    token_count: Callable[[str], int],
    chunk_size: int,
) -> list[tuple[int, int, str]]:
    """Expose whole words as packing units when a sentence exceeds budget."""
    start, _, text = span
    words = _word_spans(text)
    output: list[tuple[int, int, str]] = []
    for word_start, word_end, word_text in words:
        if token_count(word_text) > chunk_size:
            raise ValueError(
                "A single whitespace-delimited word exceeds the configured token budget; "
                "the word was left intact"
            )
        output.append((start + word_start, start + word_end, word_text))
    return output


def _overlap_suffix(
    text: str,
    *,
    absolute_start: int,
    overlap_tokens: int,
    token_count: Callable[[str], int],
) -> tuple[int, str]:
    if overlap_tokens == 0:
        return len(text), ""

    special_token_count = token_count("")

    def content_token_count(value: str) -> int:
        return max(0, token_count(value) - special_token_count)

    words = _word_spans(text)
    suffix_start = len(text)
    suffix = ""
    for start, _, word in reversed(words):
        candidate = word + suffix
        if content_token_count(candidate) > overlap_tokens:
            break
        suffix_start = start
        suffix = candidate
    return absolute_start + suffix_start, suffix


def _pack_spans(
    spans: list[tuple[int, int, str]],
    *,
    config: ChunkingConfig,
    token_count: Callable[[str], int],
) -> list[tuple[int, str, int]]:
    chunks: list[tuple[int, str, int]] = []
    current_start: int | None = None
    current_text = ""

    def append_current() -> None:
        if current_start is None or not current_text.strip():
            return
        measured = token_count(current_text)
        if measured > config.chunk_size:
            raise RuntimeError("Internal chunking error: chunk exceeds configured token budget")
        if not chunks or chunks[-1][1].strip() != current_text.strip():
            chunks.append((current_start, current_text, measured))

    for span_start, _, span_text in spans:
        span_tokens = token_count(span_text)
        if span_tokens > config.chunk_size:
            raise ValueError("Internal chunking error: oversized sentence was not split")
        if current_start is None:
            current_start = span_start
            current_text = span_text
            continue

        candidate = current_text + span_text
        if token_count(candidate) <= config.chunk_size:
            current_text = candidate
            continue

        append_current()
        overlap_start, overlap_text = _overlap_suffix(
            current_text,
            absolute_start=current_start,
            overlap_tokens=config.chunk_overlap,
            token_count=token_count,
        )
        overlap_words = _word_spans(overlap_text)
        while overlap_text and token_count(overlap_text + span_text) > config.chunk_size:
            if len(overlap_words) <= 1:
                overlap_text = ""
                overlap_start = span_start
                break
            first_end = overlap_words[0][1]
            overlap_text = overlap_text[first_end:]
            overlap_start += first_end
            overlap_words = _word_spans(overlap_text)

        if token_count(overlap_text + span_text) > config.chunk_size:
            raise ValueError("Sentence/word boundary cannot fit within the configured token budget")
        current_start = overlap_start if overlap_text else span_start
        current_text = overlap_text + span_text

    append_current()
    return chunks


def chunk_documents(
    documents: Iterable[Document],
    *,
    tokenizer: Any,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    timing_callback: Callable[[str, float], None] | None = None,
) -> list[Document]:
    """Split preprocessed page Documents using the embedding model tokenizer.

    Budgets include tokenizer-added special tokens. Sentence and paragraph
    boundaries are preferred; oversized sentences fall back to whole words.
    Each physical page is split independently and its metadata is copied to
    every returned chunk.
    """
    config = ChunkingConfig(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    tokenization_seconds = 0.0
    tokenization_calls = 0

    @lru_cache(maxsize=16_384)
    def token_count(text: str) -> int:
        nonlocal tokenization_seconds, tokenization_calls
        started = perf_counter()
        try:
            return _encoded_length(tokenizer, text)
        finally:
            tokenization_seconds += perf_counter() - started
            tokenization_calls += 1

    chunks: list[Document] = []
    for source_document in documents:
        if not isinstance(source_document, Document):
            raise TypeError("chunk_documents expects LangChain Document objects")
        content = source_document.page_content
        if not content.strip():
            continue

        sentences = _sentence_spans(content)
        bounded_spans: list[tuple[int, int, str]] = []
        for sentence in sentences:
            if token_count(sentence[2]) <= config.chunk_size:
                bounded_spans.append(sentence)
            else:
                bounded_spans.extend(
                    _split_oversized_sentence(sentence, token_count, config.chunk_size)
                )

        page_chunks = _pack_spans(
            bounded_spans,
            config=config,
            token_count=token_count,
        )
        seen_page_chunks: set[str] = set()
        page_chunk_index = 0
        for start_index, text, measured_tokens in page_chunks:
            duplicate_key = text.strip()
            if duplicate_key in seen_page_chunks:
                continue
            seen_page_chunks.add(duplicate_key)
            metadata = deepcopy(source_document.metadata)
            metadata.update(
                chunk_index=len(chunks),
                page_chunk_index=page_chunk_index,
                chunk_start_index=start_index,
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
                chunk_token_count=measured_tokens,
            )
            chunks.append(Document(page_content=text, metadata=metadata))
            page_chunk_index += 1
    if timing_callback is not None:
        timing_callback("tokenization_seconds", tokenization_seconds)
        timing_callback("tokenization_calls", float(tokenization_calls))
    return chunks
