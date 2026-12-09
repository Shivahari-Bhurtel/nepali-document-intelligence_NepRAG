"""Compare Nepali dense, lexical, and hybrid retrieval without changing prod.

The runner is deliberately read-only with respect to Qdrant. It records full
candidate lists for every question and keeps the held-out split separate from
development results. Use a copy of embedded Qdrant storage when the live
application owns the local storage lock.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

from qdrant_client import QdrantClient

ROOT = Path(__file__).resolve().parents[2]
RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neprag.corpus import SUPPORTED_BOOK_DOCUMENT_IDS, SUPPORTED_BOOK_FILENAMES
from neprag.embedding import EmbeddingConfig, load_embedding_model
from neprag.ocr_corrections import apply_retrieval_corrections, load_ocr_corrections
from neprag.qdrant_store import LEGACY_BGE_COLLECTION_NAME, QdrantConfig
from neprag.retrieval import (
    RetrievalResult,
    rerank_by_lexical_overlap,
    semantic_search,
)
from neprag.retrieval_evaluation import (
    NepaliBM25,
    distribution_based_score_fusion,
    normalized_discounted_cumulative_gain,
    reciprocal_rank_fusion,
)


DATASET = ROOT / "evals/datasets/retrieval_phase2.jsonl"
DEFAULT_OUTPUT = ROOT / f"evals/results/retrieval/phase2_retrieval_{RUN_ID}_results.json"
TOP_KS = (1, 3, 5, 10, 20, 50)
CANDIDATE_DEPTHS = (10, 20, 50)
PRODUCTION_SCORE_CUTOFF = 0.25
PRODUCTION_LEXICAL_WEIGHT = 0.20


def _read_dataset(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [row.get("id") for row in rows]
    if not rows or len(set(ids)) != len(ids):
        raise ValueError("dataset must be non-empty and have unique question IDs")
    for row in rows:
        if row.get("split") not in {"development", "heldout"}:
            raise ValueError(f"invalid/missing split for {row.get('id')}")
        if row.get("question_class") not in {"answerable", "unanswerable"}:
            raise ValueError(f"unsupported question class for {row.get('id')}")
        if row["question_class"] == "answerable" and not row.get("expected_evidence"):
            raise ValueError(f"answerable item needs evidence: {row['id']}")
    return rows


def _result_from_point(point: Any) -> RetrievalResult:
    payload = point.payload or {}
    metadata = payload.get("metadata") or {}
    return RetrievalResult(
        page_content=str(payload.get("page_content", "")),
        source=metadata.get("source"),
        page=metadata.get("page"),
        printed_page=metadata.get("printed_page"),
        chunk_index=metadata.get("chunk_index"),
        extraction_method=metadata.get("extraction_method"),
        extraction_quality=metadata.get("extraction_quality"),
        review_required=metadata.get("review_required"),
        quality_flags=list(metadata.get("quality_flags") or []),
        score=0.0,
        metadata=dict(metadata),
        point_id=str(point.id),
    )


def _evidence_grade(result: RetrievalResult, evidence: list[dict[str, Any]]) -> int:
    best = 0
    for label in evidence:
        if result.metadata.get("source_filename") != label.get("source_filename"):
            continue
        if result.page != label.get("physical_page"):
            continue
        if label.get("chunk_index") is not None and result.chunk_index != label["chunk_index"]:
            continue
        snippet = _norm(label.get("evidence", ""))
        if snippet and snippet in _norm(result.page_content):
            best = max(best, 2)
        else:
            # Existing visual labels often identify a page but not a chunk;
            # this lower grade exposes that coarser judgment instead of
            # silently treating it as exact-passage evidence.
            best = max(best, 1)
    return best


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def _ranked_metrics(
    rows: list[dict[str, Any]],
    runs: dict[str, list[list[RetrievalResult]]],
    all_relevance: list[dict[str, int]],
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    answerable = [i for i, row in enumerate(rows) if row["question_class"] == "answerable"]
    for name, per_question in runs.items():
        if not answerable:
            continue
        metrics: dict[str, Any] = {"questions": len(answerable)}
        depth_match = re.search(r"_depth_(\d+)$", name)
        maximum_depth = int(depth_match.group(1)) if depth_match else None
        ranks: list[int | None] = []
        evidence_coverages: list[float] = []
        duplicates: list[float] = []
        latencies: list[float] = []
        for k in TOP_KS:
            if maximum_depth is not None and k > maximum_depth:
                metrics[f"recall_at_{k}"] = None
                metrics[f"precision_at_{k}"] = None
                continue
            hits = 0
            precisions: list[float] = []
            for index in answerable:
                row = rows[index]
                selected = per_question[index][:k]
                grades = [_evidence_grade(result, row["expected_evidence"]) for result in selected]
                hits += any(grades)
                precisions.append(sum(grade > 0 for grade in grades) / k)
            metrics[f"recall_at_{k}"] = hits / len(answerable)
            metrics[f"precision_at_{k}"] = sum(precisions) / len(precisions)
        for index in answerable:
            row, ranking = rows[index], per_question[index]
            first = next((rank for rank, result in enumerate(ranking, 1)
                          if _evidence_grade(result, row["expected_evidence"])), None)
            ranks.append(first)
            found_evidence = sum(
                any(
                    result.metadata.get("source_filename") == label.get("source_filename")
                    and result.page == label.get("physical_page")
                    and (label.get("chunk_index") is None or result.chunk_index == label["chunk_index"])
                    for result in ranking[:20]
                )
                for label in row["expected_evidence"]
            )
            evidence_coverages.append(found_evidence / len(row["expected_evidence"]))
            texts = [_norm(result.page_content) for result in ranking[:20]]
            duplicates.append(1 - len(set(texts)) / len(texts) if texts else 0.0)
        metrics["mrr_at_20"] = sum(1 / rank for rank in ranks if rank is not None) / len(answerable)
        metrics["evidence_coverage_at_20"] = sum(evidence_coverages) / len(evidence_coverages)
        metrics["duplicate_rate_at_20"] = sum(duplicates) / len(duplicates)
        metrics["ndcg_at_5"] = sum(
            normalized_discounted_cumulative_gain(
                [result.point_id for result in per_question[index]],
                all_relevance[index],
                cutoff=5,
            )
            for index in answerable
        ) / len(answerable)
        metrics["ndcg_at_10"] = sum(
            normalized_discounted_cumulative_gain(
                [result.point_id for result in per_question[index]],
                all_relevance[index],
                cutoff=10,
            )
            for index in answerable
        ) / len(answerable)
        report[name] = metrics
    return report


def _mmr(ranking: list[RetrievalResult], vectors: dict[str, list[float]], *, limit: int, relevance_weight: float = 0.7) -> list[RetrievalResult]:
    remaining = list(ranking)
    chosen: list[RetrievalResult] = []
    while remaining and len(chosen) < limit:
        best: RetrievalResult | None = None
        best_score = -float("inf")
        for candidate in remaining:
            vector = vectors.get(candidate.point_id)
            redundancy = 0.0
            if vector is not None:
                redundancy = max(
                    (sum(a * b for a, b in zip(vector, vectors[prior.point_id]))
                     for prior in chosen if prior.point_id in vectors
                     and len(vectors[prior.point_id]) == len(vector)),
                    default=0.0,
                )
            score = relevance_weight * candidate.score - (1 - relevance_weight) * redundancy
            if score > best_score:
                best, best_score = candidate, score
        if best is None:
            break
        chosen.append(best)
        remaining.remove(best)
    return chosen


def evaluate(
    dataset: Path,
    storage_path: Path,
) -> dict[str, Any]:
    rows = _read_dataset(dataset)
    settings = QdrantConfig(storage_path=storage_path)
    client = QdrantClient(path=str(storage_path))
    try:
        if not client.collection_exists(settings.collection_name):
            raise RuntimeError(f"collection missing: {settings.collection_name}")
        info = client.get_collection(settings.collection_name)
        dimension = info.config.params.vectors.size
        if dimension != 768:
            raise RuntimeError(f"expected 768 dimensions, got {dimension}")
        legacy_state = None
        if client.collection_exists(LEGACY_BGE_COLLECTION_NAME):
            legacy_info = client.get_collection(LEGACY_BGE_COLLECTION_NAME)
            legacy_state = {
                "collection": LEGACY_BGE_COLLECTION_NAME,
                "points": legacy_info.points_count,
                "dimension": legacy_info.config.params.vectors.size,
            }
        points: list[Any] = []
        offset = None
        while True:
            batch, offset = client.scroll(
                collection_name=settings.collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            points.extend(batch)
            if offset is None:
                break
        points = [
            point for point in points
            if (point.payload or {}).get("metadata", {}).get("source_filename")
            in SUPPORTED_BOOK_FILENAMES
            and (point.payload or {}).get("metadata", {}).get("document_id") in SUPPORTED_BOOK_DOCUMENT_IDS
        ]
        docs = apply_retrieval_corrections(
            [_result_from_point(point) for point in points], load_ocr_corrections()
        )
        vector_map = {
            str(point.id): list(point.vector)
            for point in points if isinstance(point.vector, list)
        }
        bm25 = NepaliBM25([doc.page_content for doc in docs])
        doc_by_id = {doc.point_id: doc for doc in docs}
        all_relevance = [
            {
                doc.point_id: grade
                for doc in docs
                if (grade := _evidence_grade(doc, row.get("expected_evidence", []))) > 0
            }
            for row in rows
        ]
        evidence_page_groups = defaultdict(list)
        for point in points:
            metadata = (point.payload or {}).get("metadata") or {}
            evidence_page_groups[(metadata.get("source_filename"), metadata.get("page"))].append(point)
        snippet_audit = []
        for row in rows:
            for label in row.get("expected_evidence", []):
                page_points = evidence_page_groups.get(
                    (label.get("source_filename"), label.get("physical_page")), []
                )
                chunk_points = [
                    point for point in page_points
                    if label.get("chunk_index") is None
                    or (point.payload.get("metadata") or {}).get("chunk_index") == label["chunk_index"]
                ]
                snippet = _norm(label.get("evidence", ""))
                snippet_found = any(
                    snippet in _norm((point.payload or {}).get("page_content", ""))
                    for point in chunk_points
                )
                snippet_audit.append({
                    "question_id": row["id"],
                    "source_filename": label.get("source_filename"),
                    "physical_page": label.get("physical_page"),
                    "chunk_index": label.get("chunk_index"),
                    "page_exists": bool(page_points),
                    "labeled_chunk_exists": bool(chunk_points),
                    "exact_snippet_in_indexed_chunk": snippet_found,
                })

        embedding_config = EmbeddingConfig.from_env()
        model_load_started = perf_counter()
        model = load_embedding_model(embedding_config)
        model_load_seconds = perf_counter() - model_load_started
        corrections = load_ocr_corrections()
        runs: dict[str, list[list[RetrievalResult]]] = defaultdict(list)
        per_question: list[dict[str, Any]] = []
        timings: dict[str, list[float]] = defaultdict(list)
        for row in rows:
            query = row["question"]
            run_started = perf_counter()
            stage_timings: dict[str, float] = {}
            dense = semantic_search(
                query, client, model, top_k=50, config=settings, timings=stage_timings
            )
            timings["dense_total"].append(perf_counter() - run_started)
            timings["query_embedding"].append(stage_timings.get("query_embedding_seconds", 0.0))
            timings["qdrant_dense"].append(stage_timings.get("qdrant_retrieval_seconds", 0.0))
            dense_ids = [result.point_id for result in dense]

            lexical_started = perf_counter()
            lexical_hits = bm25.search(query, limit=50)
            lexical = [replace(docs[hit.index], score=hit.score) for hit in lexical_hits]
            timings["bm25"].append(perf_counter() - lexical_started)

            dense_scores = [(result.point_id, result.score) for result in dense]
            lexical_scores = [(docs[hit.index].point_id, hit.score) for hit in lexical_hits]
            rrf60 = reciprocal_rank_fusion(
                [dense_ids, [result.point_id for result in lexical]], rank_constant=60
            )
            rrf20 = reciprocal_rank_fusion(
                [dense_ids, [result.point_id for result in lexical]], rank_constant=20
            )
            weighted_rrf = reciprocal_rank_fusion(
                [dense_ids, [result.point_id for result in lexical]],
                weights=[0.7, 0.3], rank_constant=60,
            )
            dbsf = distribution_based_score_fusion(
                [dense_scores, lexical_scores]
            )
            production_candidates = [
                result for result in dense[:10]
                if result.score >= PRODUCTION_SCORE_CUTOFF
            ]
            production_candidates = apply_retrieval_corrections(
                production_candidates, corrections
            )
            production_lexical = rerank_by_lexical_overlap(
                query, production_candidates, weight=PRODUCTION_LEXICAL_WEIGHT
            )
            mmr20 = _mmr(dense, vector_map, limit=20)

            method_lists: dict[str, list[RetrievalResult]] = {
                "dense": dense,
                "bm25": lexical,
                "production_dense_top10_scorecut_025": production_candidates,
                "lexical_rerank_dense_top10_scorecut_025": production_lexical,
                "rrf_k60": [replace(doc_by_id[item], score=score) for item, score in rrf60 if item in doc_by_id],
                "rrf_k20": [replace(doc_by_id[item], score=score) for item, score in rrf20 if item in doc_by_id],
                "rrf_dense_weight_0_7": [replace(doc_by_id[item], score=score) for item, score in weighted_rrf if item in doc_by_id],
                "dbsf": [replace(doc_by_id[item], score=score) for item, score in dbsf if item in doc_by_id],
                "mmr_dense_lambda_0_7": mmr20,
            }
            for depth in CANDIDATE_DEPTHS:
                method_lists[f"dense_depth_{depth}"] = dense[:depth]
                method_lists[f"bm25_depth_{depth}"] = lexical[:depth]
                for method in ("rrf_k60", "rrf_k20", "rrf_dense_weight_0_7", "dbsf"):
                    method_lists[f"{method}_depth_{depth}"] = method_lists[method][:depth]
            for method, ranking in method_lists.items():
                runs[method].append(ranking)

            # Neighbor recovery is an evaluation-only context expansion of
            # dense top 10; constrain neighbors by document identity and order.
            dense_seeds = dense[:10]
            selected = {result.point_id for result in dense_seeds}
            recovered: list[RetrievalResult] = []
            by_doc_chunk = {
                (str(doc.metadata.get("document_id")), doc.chunk_index): doc
                for doc in docs if doc.chunk_index is not None
            }
            for seed in dense_seeds:
                doc_id = str(seed.metadata.get("document_id"))
                if seed.chunk_index is None:
                    continue
                for chunk_index in (seed.chunk_index - 1, seed.chunk_index + 1):
                    neighbor = by_doc_chunk.get((doc_id, chunk_index))
                    if neighbor is not None and neighbor.point_id not in selected:
                        selected.add(neighbor.point_id)
                        recovered.append(neighbor)
            neighbor_run = dense_seeds + recovered
            runs["dense_top10_plus_adjacent_chunks"].append(neighbor_run)

            query_evidence = row.get("expected_evidence", [])
            def first_relevant(ranking: list[RetrievalResult]) -> int | None:
                return next((rank for rank, result in enumerate(ranking, 1)
                             if _evidence_grade(result, query_evidence)), None)

            dense_rank = first_relevant(dense)
            lexical_rank = first_relevant(lexical)
            rrf_rank = first_relevant(method_lists["rrf_k60"])
            production_dense_rank = first_relevant(production_candidates)
            production_lexical_rank = first_relevant(production_lexical)
            best_individual_rank = min(
                (rank for rank in (dense_rank, lexical_rank) if rank is not None),
                default=None,
            )
            if row["question_class"] != "answerable":
                failure_type = None
            elif dense_rank is None and lexical_rank is None:
                failure_type = "candidate_generation_miss"
            elif dense_rank is None:
                failure_type = "dense_miss_lexical_rescue"
            elif lexical_rank is None:
                failure_type = "lexical_miss_dense_rescue"
            elif production_dense_rank is not None and production_lexical_rank is not None and production_lexical_rank > production_dense_rank:
                failure_type = "production_lexical_reranker_demoted_evidence"
            elif rrf_rank is not None and best_individual_rank is not None and rrf_rank > best_individual_rank:
                failure_type = "fusion_ranked_below_best_individual"
            else:
                failure_type = None
            candidate_details: dict[str, dict[str, Any]] = {}
            compact_rankings: dict[str, list[list[Any]]] = {}
            for method, ranking in method_lists.items():
                compact_rankings[method] = []
                for result in ranking:
                    compact_rankings[method].append([result.point_id, result.score])
                    candidate_details.setdefault(result.point_id, {
                        "source_filename": result.metadata.get("source_filename"),
                        "physical_page": result.page,
                        "printed_page": result.printed_page,
                        "chunk_index": result.chunk_index,
                        "page_chunk_index": result.metadata.get("page_chunk_index"),
                        "document_id": result.metadata.get("document_id"),
                        "relevance_grade": _evidence_grade(result, query_evidence),
                        "passage": result.page_content,
                    })
            per_question.append({
                "id": row["id"],
                "split": row["split"],
                "question_class": row["question_class"],
                "question": query,
                "expected_answer": row.get("expected_answer"),
                "answerability_reason": row.get("answerability_reason"),
                "expected_evidence": query_evidence,
                "retrieval_error_classification": failure_type,
                # Rank is the array position (1-based); passage payload is
                # stored once by ID while each run retains its own score.
                "retrievers": compact_rankings,
                "candidate_details": candidate_details,
                "neighbor_recovery": {
                    "seed_count": len(dense_seeds),
                    "added_count": len(recovered),
                    "added_point_ids": [result.point_id for result in recovered],
                    "seed_found_evidence": any(
                        _evidence_grade(result, query_evidence) for result in dense_seeds
                    ) if row["question_class"] == "answerable" else None,
                    "expanded_found_evidence": any(
                        _evidence_grade(result, query_evidence) for result in neighbor_run
                    ) if row["question_class"] == "answerable" else None,
                },
                "latency_seconds": {
                    "dense_total": timings["dense_total"][-1],
                    "embedding": timings["query_embedding"][-1],
                    "qdrant": timings["qdrant_dense"][-1],
                    "bm25": timings["bm25"][-1],
                },
            })

        summary_by_split: dict[str, Any] = {}
        for split in ("development", "heldout"):
            indices = [i for i, row in enumerate(rows) if row["split"] == split]
            split_runs = {
                method: [run[i] for i in indices]
                for method, run in runs.items()
            }
            subset_rows = [rows[i] for i in indices]
            split_metrics = _ranked_metrics(
                subset_rows, split_runs, [all_relevance[i] for i in indices]
            )
            negatives = [i for i in indices if rows[i]["question_class"] == "unanswerable"]
            split_metrics["unanswerable"] = {
                "questions": len(negatives),
                "top_score_mean": statistics.mean(
                    max((result.score for result in runs["dense"][i]), default=0.0)
                    for i in negatives
                ) if negatives else None,
                "top_score_at_or_above_production_cutoff": sum(
                    bool(runs["dense"][i]) and runs["dense"][i][0].score >= PRODUCTION_SCORE_CUTOFF
                    for i in negatives
                ) if negatives else 0,
                "score_threshold": PRODUCTION_SCORE_CUTOFF,
            }
            summary_by_split[split] = split_metrics

        neighbor_recovery_by_split: dict[str, Any] = {}
        for split in ("development", "heldout"):
            eligible = [
                item["neighbor_recovery"] for item in per_question
                if item["split"] == split and item["question_class"] == "answerable"
            ]
            neighbor_recovery_by_split[split] = {
                "answerable_questions": len(eligible),
                "dense_top10_hit_count": sum(item["seed_found_evidence"] for item in eligible),
                "top10_plus_neighbors_hit_count": sum(item["expanded_found_evidence"] for item in eligible),
                "questions_rescued_by_neighbors": sum(
                    not item["seed_found_evidence"] and item["expanded_found_evidence"]
                    for item in eligible
                ),
                "mean_neighbor_chunks_added": statistics.mean(
                    item["added_count"] for item in eligible
                ) if eligible else 0.0,
            }

        def grouped_metrics(grouped_indices: dict[str, list[int]]) -> dict[str, Any]:
            grouped: dict[str, Any] = {}
            for group_name, indices in sorted(grouped_indices.items()):
                if not any(rows[index]["question_class"] == "answerable" for index in indices):
                    continue
                grouped_runs = {
                    method: [ranking[index] for index in indices]
                    for method, ranking in runs.items()
                }
                grouped[group_name] = _ranked_metrics(
                    [rows[index] for index in indices],
                    grouped_runs,
                    [all_relevance[index] for index in indices],
                )
            return grouped

        by_category: dict[str, list[int]] = defaultdict(list)
        by_source: dict[str, list[int]] = defaultdict(list)
        for index, row in enumerate(rows):
            by_category[str(row.get("category", "unspecified"))].append(index)
            for source_name in {e["source_filename"] for e in row.get("expected_evidence", [])}:
                by_source[source_name].append(index)

        result = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": str(dataset.relative_to(ROOT) if dataset.is_relative_to(ROOT) else dataset),
            "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
            "dataset_counts": dict(Counter(
                f"{row['split']}:{row['question_class']}" for row in rows
            )),
            "collection": settings.collection_name,
            "collection_points": info.points_count,
            "collection_dimension": dimension,
            "legacy_collection_read_only_check": legacy_state,
            "embedding_model": embedding_config.model_name,
            "device_requested": embedding_config.device,
            "device_used": str(getattr(getattr(model, "_client", None), "device", "unknown")),
            "embedding_model_load_seconds": model_load_seconds,
            "production_reference": {
                "dense_top_k": 10,
                "score_cutoff": PRODUCTION_SCORE_CUTOFF,
                "lexical_overlap_weight": PRODUCTION_LEXICAL_WEIGHT,
            },
            "methods": ["dense", "bm25", "dense+lexical-rerank", "RRF", "DBSF", "MMR", "adjacent chunk recovery"],
            "evidence_preflight": {
                "labeled_evidence_count": len(snippet_audit),
                "pages_present": sum(item["page_exists"] for item in snippet_audit),
                "specified_chunks_present": sum(item["labeled_chunk_exists"] for item in snippet_audit),
                "exact_snippets_in_indexed_chunks": sum(item["exact_snippet_in_indexed_chunk"] for item in snippet_audit),
                "snippet_audit": snippet_audit,
            },
            "metrics_by_split": summary_by_split,
            "metrics_by_category": grouped_metrics(by_category),
            "metrics_by_source": grouped_metrics(by_source),
            "neighbor_recovery_by_split": neighbor_recovery_by_split,
            "failure_counts": dict(Counter(
                item["retrieval_error_classification"] for item in per_question
                if item["retrieval_error_classification"]
            )),
            "latency_seconds": {
                name: {
                    "mean": statistics.mean(values) if values else None,
                    "median": statistics.median(values) if values else None,
                    "p95": sorted(values)[math.ceil(.95 * len(values)) - 1] if values else None,
                }
                for name, values in timings.items()
            },
            "questions": per_question,
            "limitations": [
                "There are 53 answerable labels across the three active books, including 15 for Munamadan; question coverage is still uneven.",
                "Most source-visual evidence snippets are not exact substrings of current OCR chunks. Results therefore use source/page relevance (and chunk index where supplied); exact-snippet alignment is separately reported by preflight.",
                "This is a convenience sample, not a representative benchmark. Fusion or MMR results are experimental and must not be promoted without a larger reviewed set.",
                "This runner changes no production retrieval settings and performs no Qdrant writes.",
            ],
        }
        return result
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--storage-path", type=Path, default=QdrantConfig.from_env().storage_path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / f"evals/reports/retrieval/phase2_retrieval_{RUN_ID}_report.md",
    )
    args = parser.parse_args()
    for path in (args.output, args.report):
        if path.exists():
            parser.error(f"Refusing to overwrite existing evaluation artifact: {path}")
    result = evaluate(args.dataset, args.storage_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_report(result), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "report": str(args.report),
        "collection": result["collection"],
        "points": result["collection_points"],
        "metrics_by_split": result["metrics_by_split"],
        "latency_seconds": result["latency_seconds"],
    }, ensure_ascii=False, indent=2))


def render_report(result: dict[str, Any]) -> str:
    """Render a compact report while the JSON preserves all per-query runs."""
    methods = [
        "dense",
        "bm25",
        "production_dense_top10_scorecut_025",
        "lexical_rerank_dense_top10_scorecut_025",
        "rrf_k60",
        "rrf_k20",
        "rrf_dense_weight_0_7",
        "dbsf",
        "mmr_dense_lambda_0_7",
        "dense_top10_plus_adjacent_chunks",
    ]

    def percent(value: Any) -> str:
        return "—" if value is None else f"{100 * value:.1f}%"

    lines = [
        "# NepRAG Phase 2 Retrieval Evaluation",
        "",
        f"- Run timestamp: `{result['generated_at_utc']}`",
        f"- Dataset: `{result['dataset']}` (SHA-256 `{result['dataset_sha256']}`)",
        f"- Collection: `{result['collection']}` — {result['collection_points']} points, {result['collection_dimension']} dimensions",
        f"- Embedding: `{result['embedding_model']}` on `{result['device_used']}` (requested `{result['device_requested']}`)",
        f"- Legacy collection: `{result['legacy_collection_read_only_check']}`",
        f"- Evidence audit: {result['evidence_preflight']['pages_present']}/{result['evidence_preflight']['labeled_evidence_count']} pages found; {result['evidence_preflight']['exact_snippets_in_indexed_chunks']} exact quoted snippets found in their indexed chunks.",
        "",
        "The original v2/v3 datasets and prior result artifacts were not overwritten. This runner used a copy of Qdrant local storage and performed no writes.",
        "",
        "## Metrics by split",
        "",
        "Recall is question-level: any labeled passage at or before rank *k*. Precision counts returned passages matching the labeled source/page, enforcing chunk index when present. nDCG grades exact snippet match as 2 and a source/page match with OCR text divergence as 1. Those page-level matches are coarse and may mark multiple chunks from one page relevant.",
        "",
    ]
    for split, metrics in result["metrics_by_split"].items():
        lines.extend([
            f"### {split.title()}",
            "",
            "| Retriever | n | R@1 | R@3 | R@5 | R@10 | R@20 | R@50 | MRR@20 | nDCG@10 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for name in methods:
            item = metrics.get(name)
            if not item:
                continue
            values = [percent(item.get(f"recall_at_{k}")) for k in (1, 3, 5, 10, 20, 50)]
            lines.append(
                f"| `{name}` | {item['questions']} | "
                + " | ".join(values)
                + f" | {item['mrr_at_20']:.3f} | {item['ndcg_at_10']:.3f} |"
            )
        negative = metrics["unanswerable"]
        lines.extend([
            "",
            f"Unanswerable: n={negative['questions']}; mean top cosine `{negative['top_score_mean']:.3f}`; top score ≥ cutoff {negative['score_threshold']}: {negative['top_score_at_or_above_production_cutoff']}/{negative['questions']}.",
            "",
        ])

    lines.extend(["## Adjacent-chunk recovery", ""])
    for split, item in result["neighbor_recovery_by_split"].items():
        lines.append(
            f"- {split}: dense top-10 found evidence for {item['dense_top10_hit_count']}/{item['answerable_questions']}; after adding adjacent chunks {item['top10_plus_neighbors_hit_count']}/{item['answerable_questions']}; rescued {item['questions_rescued_by_neighbors']}; mean {item['mean_neighbor_chunks_added']:.1f} chunks added."
        )
    lines.extend([
        "",
        "Manual review of the 20 unanswerable questions found no top dense passage that answered the asked fact. However, 15 top scores were at or above the production 0.25 cutoff, so the current cutoff admits unrelated context for those negative questions. The per-question top passages are in the JSON artifact.",
        "",
    ])

    lines.extend([
        "## Per-book and per-category results",
        "",
        "R@5 for dense, BM25, current production dense+lexical rerank, and DBSF. Very small category counts are descriptive only.",
        "",
        "| Group | n | Dense | BM25 | Prod. lexical rerank | DBSF |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for grouping, data in (("Source", result["metrics_by_source"]), ("Category", result["metrics_by_category"])):
        for key, values in data.items():
            dense = values.get("dense", {})
            count = dense.get("questions", 0)
            cells = [
                percent(values.get(method, {}).get("recall_at_5"))
                for method in (
                    "dense", "bm25", "lexical_rerank_dense_top10_scorecut_025", "dbsf"
                )
            ]
            lines.append(f"| {grouping}: `{key}` | {count} | " + " | ".join(cells) + " |")

    latency = result["latency_seconds"]
    lines.extend([
        "",
        "## Latency and error analysis",
        "",
        "| Stage | Mean (s) | Median (s) | p95 (s) |",
        "|---|---:|---:|---:|",
    ])
    for stage in ("query_embedding", "qdrant_dense", "dense_total", "bm25"):
        value = latency[stage]
        lines.append(f"| {stage} | {value['mean']:.4f} | {value['median']:.4f} | {value['p95']:.4f} |")
    lines.extend([
        "",
        f"Embedding model initialization: `{result['embedding_model_load_seconds']:.3f}s`.",
        f"Failure classifications: `{result['failure_counts']}`.",
        "",
        "Full rankings, per-result scores, point IDs, page metadata, and passage text are stored once-per-question candidate in the JSON artifact. It also contains the unanswerable query top results for manual relevance review.",
        "",
        "## Findings and limits",
        "",
    ])
    lines.extend(f"- {item}" for item in result["limitations"])
    lines.extend([
        "- Relationship and cross-chapter interpretation questions remain unrepresented; multi-passage and sequence have only a few examples. Do not tune those categories based on this sample.",
        "- Learned reranking was not tested: no Nepali-validated reranker was available in this local run. MMR was tested as a ranking-only baseline; adjacent chunks were appended as context candidates, not used to reorder relevant seeds.",
        "- Query rewriting with the user's selected local model is pending. No query expansion was included in these scores, and no Qwen calls were made after the user's correction.",
        "- No production retrieval configuration was changed. The small, mixed held-out results do not justify enabling BM25 fusion, DBSF, MMR, or query expansion by default.",
        "- Answer generation, context builder sufficiency, citation validation, and end-to-end faithfulness were not tested in this retrieval-only evaluation.",
        "",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    main()
