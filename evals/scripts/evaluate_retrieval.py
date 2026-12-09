"""Measure Recall@K and MRR against manually verified NepRAG passages."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qdrant_client import QdrantClient

from neprag.context_builder import build_context
from neprag.embedding import EmbeddingConfig, load_embedding_model
from neprag.qdrant_store import QdrantConfig
from neprag.retrieval import RetrievalResult, rerank_by_lexical_overlap, semantic_search


DEFAULT_DATASET = PROJECT_ROOT / "evals" / "datasets" / "archive" / "retrieval_quality_baseline.jsonl"


def load_dataset(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as dataset:
        for line_number, line in enumerate(dataset, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from error
            if not isinstance(item, dict) or not {
                "id", "question", "answerable", "expected_evidence"
            }.issubset(item):
                raise ValueError(f"Missing retrieval evaluation fields on line {line_number}")
            if not isinstance(item["answerable"], bool):
                raise ValueError(f"answerable must be boolean on line {line_number}")
            evidence = item["expected_evidence"]
            if not isinstance(evidence, list) or (item["answerable"] and not evidence):
                raise ValueError(f"Invalid expected_evidence on line {line_number}")
            items.append(item)
    if not items:
        raise ValueError(f"Evaluation dataset is empty: {path}")
    return items


def _matches(result: RetrievalResult, evidence: dict[str, Any]) -> bool:
    metadata = result.metadata
    return (
        metadata.get("source_filename") == evidence.get("source_filename")
        and result.page == evidence.get("physical_page")
        and (
            evidence.get("chunk_index") is None
            or result.chunk_index == evidence.get("chunk_index")
        )
    )


def metrics_from_ranks(ranks: list[int | None]) -> dict[str, float | int]:
    """Compute answerable-query retrieval metrics; unanswerable items are omitted."""
    if not ranks:
        return {"questions": 0, "recall_at_1": 0.0, "recall_at_3": 0.0,
                "recall_at_5": 0.0, "mrr": 0.0}
    count = len(ranks)
    return {
        "questions": count,
        "recall_at_1": sum(rank is not None and rank <= 1 for rank in ranks) / count,
        "recall_at_3": sum(rank is not None and rank <= 3 for rank in ranks) / count,
        "recall_at_5": sum(rank is not None and rank <= 5 for rank in ranks) / count,
        "mrr": sum(1 / rank for rank in ranks if rank is not None) / count,
    }


def _latency_percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def evaluate(dataset_path: Path, *, top_k: int = 10, context_chars: int = 800) -> dict[str, Any]:
    if top_k < 1:
        raise ValueError("top_k must be positive")
    items = load_dataset(dataset_path)
    config = QdrantConfig.from_env()
    client = QdrantClient(path=str(config.storage_path))
    try:
        if not client.collection_exists(config.collection_name):
            raise ValueError(f"Qdrant collection is missing: {config.collection_name}")
        collection = client.get_collection(config.collection_name)
        vectors = collection.config.params.vectors
        if getattr(vectors, "size", None) != config.vector_size:
            raise ValueError("Active Qdrant collection dimension does not match configuration")

        model = load_embedding_model(EmbeddingConfig.from_env())
        detail_rows: list[dict[str, Any]] = []
        answerable_ranks: list[int | None] = []
        per_document: dict[str, list[int | None]] = defaultdict(list)
        latencies: list[float] = []
        unanswerable_with_results = 0
        score_samples: list[dict[str, Any]] = []
        retrieved_total = selected_total = relevant_discarded = 0
        context_skipped_over_limit = context_skipped_duplicates = 0
        context_sizes: list[int] = []
        reranker_latencies: list[float] = []
        reranked_context_selected = reranked_context_discarded = 0
        reranker_weights = (0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.24)
        reranked_ranks: dict[float, list[int | None]] = {weight: [] for weight in reranker_weights}

        for item in items:
            evidence = item["expected_evidence"]
            timings: dict[str, float] = {}
            started = perf_counter()
            results = semantic_search(
                item["question"], client, model, top_k=top_k,
                config=config, timings=timings,
            )
            wall_seconds = perf_counter() - started
            latencies.append(wall_seconds)
            built_context = build_context(results, max_chars=context_chars)
            selected_point_ids = {reference.point_id for reference in built_context.sources}
            relevant_point_ids = {
                result.point_id for result in results
                if any(_matches(result, expected) for expected in evidence)
            }
            retrieved_total += len(results)
            selected_total += len(built_context.sources)
            relevant_discarded += len(relevant_point_ids - selected_point_ids)
            context_skipped_over_limit += built_context.skipped_over_limit
            context_skipped_duplicates += built_context.skipped_duplicates
            context_sizes.append(built_context.character_count)
            rerank_started = perf_counter()
            reranked_for_context = rerank_by_lexical_overlap(item["question"], results, weight=0.20)
            reranker_latencies.append(perf_counter() - rerank_started)
            reranked_context = build_context(reranked_for_context, max_chars=context_chars)
            reranked_selected_ids = {reference.point_id for reference in reranked_context.sources}
            reranked_context_selected += len(reranked_context.sources)
            reranked_context_discarded += len(relevant_point_ids - reranked_selected_ids)
            rank = next(
                (index for index, result in enumerate(results, start=1)
                 if any(_matches(result, expected) for expected in evidence)),
                None,
            )
            evidence_ranks = [
                next(
                    (index for index, result in enumerate(results, start=1)
                     if _matches(result, expected)),
                    None,
                )
                for expected in evidence
            ]
            if item["answerable"]:
                for weight in reranker_weights:
                    reranked = rerank_by_lexical_overlap(item["question"], results, weight=weight)
                    reranked_rank = next(
                        (index for index, result in enumerate(reranked, start=1)
                         if any(_matches(result, expected) for expected in evidence)),
                        None,
                    )
                    reranked_ranks[weight].append(reranked_rank)
            if item["answerable"]:
                matched_scores = [
                    result.score for result in results
                    if any(_matches(result, expected) for expected in evidence)
                ]
                score_samples.extend(
                    {"answerable": True, "score": score} for score in matched_scores
                )
            elif results:
                score_samples.append({"answerable": False, "score": results[0].score})
            if item["answerable"]:
                answerable_ranks.append(rank)
                for source_name in {e.get("source_filename") for e in evidence}:
                    if source_name:
                        per_document[source_name].append(rank)
            elif results:
                unanswerable_with_results += 1

            detail = {
                "id": item["id"],
                "category": item.get("category"),
                "question": item["question"],
                "answerable": item["answerable"],
                "expected_answer": item.get("expected_answer"),
                "expected_evidence": evidence,
                "relevant_rank": rank,
                "expected_evidence_ranks": evidence_ranks,
                "evidence_complete_at_5": (
                    all(value is not None and value <= 5 for value in evidence_ranks)
                    if item["answerable"] else None
                ),
                "retrieved_passage_count": len(results),
                "selected_passage_count": len(built_context.sources),
                "relevant_passages_discarded": len(relevant_point_ids - selected_point_ids),
                "context_character_count": built_context.character_count,
                "context_skipped_over_limit": built_context.skipped_over_limit,
                "context_skipped_duplicates": built_context.skipped_duplicates,
                "recall_at_1": bool(rank is not None and rank <= 1) if item["answerable"] else None,
                "recall_at_3": bool(rank is not None and rank <= 3) if item["answerable"] else None,
                "recall_at_5": bool(rank is not None and rank <= 5) if item["answerable"] else None,
                "latency_seconds": wall_seconds,
                "query_embedding_seconds": timings.get("query_embedding_seconds"),
                "qdrant_retrieval_seconds": timings.get("qdrant_retrieval_seconds"),
                "top_results": [
                    {
                        "rank": index,
                        "source_filename": result.metadata.get("source_filename"),
                        "physical_page": result.page,
                        "chunk_index": result.chunk_index,
                        "point_id": result.point_id,
                        "score": result.score,
                        "extraction_method": result.extraction_method,
                        "review_required": result.review_required,
                        "passage_preview": result.page_content[:240],
                    }
                    for index, result in enumerate(results, start=1)
                ],
            }
            detail_rows.append(detail)

        summary = metrics_from_ranks(answerable_ranks)
        summary[f"mrr_at_{top_k}"] = summary["mrr"]
        summary["unanswerable_questions"] = sum(not item["answerable"] for item in items)
        summary["unanswerable_with_retrieved_results"] = unanswerable_with_results
        summary["mean_latency_seconds"] = statistics.mean(latencies)
        summary["median_latency_seconds"] = statistics.median(latencies)
        summary["p95_latency_seconds"] = _latency_percentile(latencies, 0.95)
        summary["per_document"] = {
            filename: metrics_from_ranks(ranks)
            for filename, ranks in sorted(per_document.items())
        }
        summary["score_distribution"] = {
            label: {
                "count": len(values),
                "min": min(values) if values else None,
                "median": statistics.median(values) if values else None,
                "max": max(values) if values else None,
            }
            for label, values in (
                ("grounded_relevant_passages", [x["score"] for x in score_samples if x["answerable"]]),
                ("unanswerable_top_results", [x["score"] for x in score_samples if not x["answerable"]]),
            )
        }
        summary["context_construction"] = {
            "max_context_chars": context_chars,
            "retrieved_passage_count": retrieved_total,
            "selected_passage_count": selected_total,
            "relevant_passages_discarded": relevant_discarded,
            "passages_skipped_over_limit": context_skipped_over_limit,
            "duplicates_skipped": context_skipped_duplicates,
            "passage_truncation": False,
            "median_context_characters": statistics.median(context_sizes) if context_sizes else 0,
            "reranked_weight_0_20_selected_passages": reranked_context_selected,
            "reranked_weight_0_20_relevant_passages_discarded": reranked_context_discarded,
        }
        summary["lexical_reranker_latency_seconds"] = {
            "median": statistics.median(reranker_latencies) if reranker_latencies else 0.0,
            "p95": _latency_percentile(reranker_latencies, 0.95) if reranker_latencies else 0.0,
            "median_retrieval_plus_reranker": (
                statistics.median(latencies) + statistics.median(reranker_latencies)
                if reranker_latencies else statistics.median(latencies)
            ),
        }
        threshold_sweep: dict[str, Any] = {}
        for threshold in (0.15, 0.25, 0.40, 0.55, 0.65):
            answerable_filtered_ranks: list[int | None] = []
            false_abstentions = 0
            baseline_retrieval_misses = 0
            unanswerable_rejections = 0
            for item, detail in zip(items, detail_rows, strict=True):
                kept = [row for row in detail["top_results"] if row["score"] >= threshold]
                if item["answerable"]:
                    filtered_rank = next(
                        (index for index, row in enumerate(kept, start=1)
                         if any(
                             row["source_filename"] == e.get("source_filename")
                             and row["physical_page"] == e.get("physical_page")
                             and (e.get("chunk_index") is None or row["chunk_index"] == e.get("chunk_index"))
                             for e in item["expected_evidence"]
                         )),
                        None,
                    )
                    answerable_filtered_ranks.append(filtered_rank)
                    baseline_hit = detail["relevant_rank"] is not None
                    baseline_retrieval_misses += not baseline_hit
                    false_abstentions += baseline_hit and filtered_rank is None
                else:
                    unanswerable_rejections += not kept
            threshold_sweep[str(threshold)] = {
                **metrics_from_ranks(answerable_filtered_ranks),
                "answerable_false_abstentions": false_abstentions,
                "answerable_baseline_retrieval_misses": baseline_retrieval_misses,
                "false_abstention_rate_among_baseline_hits": (
                    false_abstentions / (len(answerable_filtered_ranks) - baseline_retrieval_misses)
                    if len(answerable_filtered_ranks) > baseline_retrieval_misses else None
                ),
                "unanswerable_rejections": unanswerable_rejections,
                "unanswerable_rejection_rate": (
                    unanswerable_rejections / summary["unanswerable_questions"]
                    if summary["unanswerable_questions"] else None
                ),
            }
        summary["threshold_sweep_top_k"] = threshold_sweep
        summary["local_lexical_rerank_sweep"] = {
            str(weight): metrics_from_ranks(ranks)
            for weight, ranks in reranked_ranks.items()
        }
        summary["recall_at_10"] = (
            sum(rank is not None and rank <= 10 for rank in answerable_ranks)
            / len(answerable_ranks) if answerable_ranks else 0.0
        )
        summary["local_lexical_rerank_sweep_at_10"] = {
            str(weight): (
                sum(rank is not None and rank <= 10 for rank in ranks) / len(ranks)
                if ranks else 0.0
            )
            for weight, ranks in reranked_ranks.items()
        }
        return {
            "collection": config.collection_name,
            "embedding_model": model.model_name,
            "top_k": top_k,
            "items": detail_rows,
            "summary": summary,
        }
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--context-chars", type=int, default=800)
    args = parser.parse_args()
    try:
        result = evaluate(args.dataset, top_k=args.top_k, context_chars=args.context_chars)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
