"""Small, dependency-free helpers for reproducible retrieval experiments.

These helpers are intentionally separate from production retrieval. Nepali
text is tokenized conservatively: NFC, case folding, and Unicode letter/mark/
number runs. No stop words or stemming are applied, so names and rare literary
terms remain available to lexical matching.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Hashable, Sequence


def nepali_lexical_tokens(text: str) -> list[str]:
    """Split text into conservative Unicode word/number tokens."""
    normalized = unicodedata.normalize("NFC", text).casefold()
    tokens: list[str] = []
    current: list[str] = []
    for char in normalized:
        category = unicodedata.category(char)
        if category[0] in {"L", "N"} or (category[0] == "M" and current):
            current.append(char)
        elif current:
            tokens.append("".join(current))
            current.clear()
    if current:
        tokens.append("".join(current))
    return tokens


def validate_query_rewrite(
    original: str,
    rewritten: str,
    *,
    expected_answer: str | None = None,
    minimum_term_overlap: float = 0.40,
) -> dict[str, object]:
    """Reject empty, unchanged, answer-leaking, or meaning-drifting rewrites."""
    if not math.isfinite(minimum_term_overlap) or not 0 <= minimum_term_overlap <= 1:
        raise ValueError("minimum_term_overlap must be finite and in [0, 1]")
    original = unicodedata.normalize("NFC", re.sub(r"\s+", " ", original)).strip()
    rewritten = unicodedata.normalize("NFC", re.sub(r"\s+", " ", rewritten)).strip()
    original_terms = {term for term in nepali_lexical_tokens(original) if len(term) >= 3}
    rewritten_terms = set(nepali_lexical_tokens(rewritten))
    overlap = len(original_terms & rewritten_terms) / len(original_terms) if original_terms else 0.0
    original_numbers = set(re.findall(r"[0-9०-९]+", original))
    rewritten_numbers = set(re.findall(r"[0-9०-९]+", rewritten))
    preserves_numbers = original_numbers.issubset(rewritten_numbers)
    leaks_answer = bool(
        expected_answer
        and unicodedata.normalize("NFC", expected_answer).strip()
        and unicodedata.normalize("NFC", expected_answer).strip() in rewritten
    )
    if not rewritten or rewritten == original:
        reason = "empty_or_unchanged"
    elif not preserves_numbers:
        reason = "number_or_date_changed"
    elif leaks_answer:
        reason = "expected_answer_leak"
    elif overlap < minimum_term_overlap:
        reason = "low_content_term_overlap"
    else:
        reason = None
    return {
        "accepted": reason is None,
        "rejection_reason": reason,
        "content_term_overlap": overlap,
        "numbers_preserved": preserves_numbers,
        "expected_answer_leaked": leaks_answer,
    }


@dataclass(frozen=True)
class BM25Hit:
    index: int
    score: float


class NepaliBM25:
    """A simple Okapi BM25 index over an immutable passage snapshot."""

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
                if not frequency:
                    continue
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
    """Fuse ranked IDs without adding scores from incompatible retrievers."""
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


def distribution_based_score_fusion(
    rankings: Sequence[Sequence[tuple[Hashable, float]]],
    *,
    weights: Sequence[float] | None = None,
) -> list[tuple[Hashable, float]]:
    """Apply mean ± 3σ score normalization per list, then sum normalized scores.

    This is an evaluation implementation of distribution-based score fusion;
    it is not used by the application. Each input list must be ranked and have
    finite scores. Missing candidates receive no contribution from that list.
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights and rankings must have the same length")
    if any(not math.isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("weights must be finite and non-negative")
    fused: dict[Hashable, float] = {}
    first_seen: dict[Hashable, int] = {}
    sequence = 0
    for ranking, weight in zip(rankings, weights):
        values = [score for _, score in ranking]
        if any(not math.isfinite(score) for score in values):
            raise ValueError("scores must be finite")
        mean = sum(values) / len(values) if values else 0.0
        variance = sum((score - mean) ** 2 for score in values) / len(values) if values else 0.0
        deviation = math.sqrt(variance)
        lower, upper = mean - 3 * deviation, mean + 3 * deviation
        for item, score in ranking:
            normalized = (
                min(1.0, max(0.0, (score - lower) / (upper - lower)))
                if upper > lower
                else 0.5
            )
            fused[item] = fused.get(item, 0.0) + weight * normalized
            first_seen.setdefault(item, sequence)
            sequence += 1
    return sorted(fused.items(), key=lambda pair: (-pair[1], first_seen[pair[0]]))


def normalized_discounted_cumulative_gain(
    ranked_ids: Sequence[Hashable],
    relevance: dict[Hashable, int],
    *,
    cutoff: int,
) -> float:
    """Compute nDCG@k using graded relevance and exponential gain."""
    if cutoff < 1:
        raise ValueError("cutoff must be positive")

    def dcg(values: Sequence[int]) -> float:
        return sum((2**grade - 1) / math.log2(rank + 1) for rank, grade in enumerate(values, 1))

    actual = [relevance.get(item, 0) for item in ranked_ids[:cutoff]]
    ideal = sorted(relevance.values(), reverse=True)[:cutoff]
    ideal_score = dcg(ideal)
    return dcg(actual) / ideal_score if ideal_score else 0.0
