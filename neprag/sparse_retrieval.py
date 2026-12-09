"""Local sparse retrieval primitives shared by production and evaluation."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Hashable, Sequence


_SUFFIXES = ("हरू", "हरुले", "हरूलाई", "बाट", "लाई", "सँग", "पछि", "बारे", "बाटै", "मा", "ले", "को", "का", "की")
_OCR_TOKEN_NORMALIZATION = {
    # Common OCR vowel-sign confusion observed in the reviewed corpus.
    "मैहना": "महिना",
    "मैहन": "महिना",
}
_SPARSE_STOPWORDS = frozenset(
    {
        "र", "वा", "तथा", "नै", "पनि", "यो", "त्यो", "यी", "ती", "उनले",
        "मा", "ले", "को", "का", "की", "लाई", "बाट", "सँग", "बारे",
        "कहाँ", "के", "किन", "कसले", "कसलाई", "कुन", "कति", "हो", "हुन्",
        "हुन्छ", "थियो", "थिइन्", "छन्", "भयो", "गरे", "गर्छ", "गर्छिन्",
        "भन्ने", "भनी", "बताउनुहोस्", "प्रश्न", "the", "and", "or", "where",
        "when", "what", "which", "who", "is", "are", "was", "were", "be",
    }
)


def nepali_lexical_tokens(text: str) -> list[str]:
    """Tokenize Unicode Nepali text and conservatively normalize suffixes.

    Text and stored payloads are never changed. This representation is only
    for sparse matching; recognized postpositions and the temporal suffix
    ``पछि`` are removed for search, and two reviewed OCR spellings of ``महिना``
    map to the same lexical form.
    """
    normalized = unicodedata.normalize("NFC", text).casefold()
    raw: list[str] = []
    current: list[str] = []
    for char in normalized:
        category = unicodedata.category(char)
        if category[0] in {"L", "N"} or (category[0] == "M" and current):
            current.append(char)
        elif current:
            raw.append("".join(current))
            current.clear()
    if current:
        raw.append("".join(current))

    tokens: list[str] = []
    for token in raw:
        token = _OCR_TOKEN_NORMALIZATION.get(token, token)
        for suffix in _SUFFIXES:
            if token.endswith(suffix):
                stem = token[: -len(suffix)]
                if len(stem) >= 3:
                    token = stem
                break
        token = _OCR_TOKEN_NORMALIZATION.get(token, token)
        if token not in _SPARSE_STOPWORDS:
            tokens.append(token)
    return tokens


@dataclass(frozen=True)
class BM25Hit:
    index: int
    score: float


class NepaliBM25:
    """Dependency-free Okapi BM25 over an immutable passage snapshot."""

    def __init__(
        self,
        passages: Sequence[str],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not math.isfinite(k1) or k1 <= 0:
            raise ValueError("k1 must be finite and positive")
        if not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("b must be finite and in [0, 1]")
        self.k1 = k1
        self.b = b
        self.passages = tuple(passages)
        self.tokens = tuple(Counter(nepali_lexical_tokens(text)) for text in passages)
        self.lengths = tuple(sum(counts.values()) for counts in self.tokens)
        self.average_length = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        document_frequency: Counter[str] = Counter()
        for counts in self.tokens:
            document_frequency.update(counts.keys())
        self.idf = {
            term: math.log1p((len(self.tokens) - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def search(self, query: str, *, limit: int | None = None) -> list[BM25Hit]:
        """Return positive-scoring passages in descending BM25 order."""
        query_terms = set(nepali_lexical_tokens(query))
        if not query_terms or not self.tokens:
            return []
        hits: list[BM25Hit] = []
        for index, frequencies in enumerate(self.tokens):
            score = 0.0
            length_factor = (
                1.0 - self.b + self.b * self.lengths[index] / self.average_length
                if self.average_length
                else 1.0
            )
            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if frequency:
                    score += self.idf.get(term, 0.0) * (
                        frequency * (self.k1 + 1.0)
                        / (frequency + self.k1 * length_factor)
                    )
            if score > 0.0:
                hits.append(BM25Hit(index=index, score=score))
        hits.sort(key=lambda hit: (-hit.score, hit.index))
        return hits if limit is None else hits[: max(0, limit)]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Hashable]],
    *,
    weights: Sequence[float] | None = None,
    rank_constant: int = 60,
) -> list[tuple[Hashable, float]]:
    """Fuse independent result rankings without mixing score scales."""
    if rank_constant < 1:
        raise ValueError("rank_constant must be positive")
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights and rankings must have the same length")
    if any(not math.isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("weights must be finite and non-negative")
    scores: dict[Hashable, float] = {}
    first_seen: dict[Hashable, int] = {}
    sequence = 0
    for ranking, weight in zip(rankings, weights):
        seen: set[Hashable] = set()
        for rank, item in enumerate(ranking, start=1):
            if item in seen:
                continue
            seen.add(item)
            scores[item] = scores.get(item, 0.0) + weight / (rank_constant + rank)
            first_seen.setdefault(item, sequence)
            sequence += 1
    return sorted(scores.items(), key=lambda pair: (-pair[1], first_seen[pair[0]]))


@dataclass(frozen=True)
class SparseHit:
    point_id: str
    score: float
    rank: int


class SparseRetrievalIndex:
    """Immutable local BM25 snapshot with deterministic Qdrant point mapping."""

    def __init__(
        self,
        point_ids: Sequence[str],
        passages: Sequence[str],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if len(point_ids) != len(passages):
            raise ValueError("point_ids and passages must have equal lengths")
        if len(set(point_ids)) != len(point_ids):
            raise ValueError("point_ids must be unique")
        self.point_ids = tuple(str(point_id) for point_id in point_ids)
        self._index = NepaliBM25(passages, k1=k1, b=b)

    @property
    def point_count(self) -> int:
        return len(self.point_ids)

    def search(self, query: str, *, limit: int = 10) -> list[SparseHit]:
        if limit < 1:
            raise ValueError("limit must be positive")
        return [
            SparseHit(point_id=self.point_ids[hit.index], score=hit.score, rank=rank)
            for rank, hit in enumerate(self._index.search(query, limit=limit), start=1)
        ]
