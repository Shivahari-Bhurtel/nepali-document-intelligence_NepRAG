"""Fresh, fixed-setting retrieval evaluation for Checkpoint 9B.

This runner intentionally does not sweep or tune settings. It follows the
production retrieval order: dense top-k, minimum-score cutoff, OCR overlay,
then the configured lexical reranker. It never invokes answer generation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import statistics
import unicodedata
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any
from zoneinfo import ZoneInfo

from qdrant_client import QdrantClient

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neprag.embedding import (
    EMBEDDING_DIMENSION,
    MAX_SEQUENCE_LENGTH,
    EmbeddingConfig,
    get_embedding_tokenizer,
    load_embedding_model,
)
from neprag.ocr_corrections import (
    apply_retrieval_corrections,
    load_ocr_corrections,
)
from neprag.qdrant_store import QdrantConfig
from neprag.retrieval import RetrievalResult, rerank_by_lexical_overlap, semantic_search


DATASET = ROOT / "evals" / "datasets" / "retrieval_questions_v2.jsonl"
RUN_ID = datetime.now(ZoneInfo("Asia/Kathmandu")).strftime("%Y%m%dT%H%M%S%f%z")
RESULTS_PATH = ROOT / "evals" / "results" / "retrieval" / f"checkpoint9b_live_retrieval_{RUN_ID}_results.json"
REPORT_PATH = ROOT / "evals" / "reports" / "retrieval" / f"checkpoint9b_live_retrieval_{RUN_ID}_report.md"
TOP_K = 10
LEGACY_FINGERPRINT_AFTER_MIGRATION = (
    "22ace498d4001d2ded61379537df7b296362bbf424083fd703561a3a22bbf7b7"
)
UNANSWERABLE_REVIEW = {
    "external-2024-olympics": "Rejected by the score cutoff; no post-cutoff passage to assess.",
    "noanswer-prime-minister": "Rejected by the score cutoff; no post-cutoff passage to assess.",
    "noanswer-olympics-en": "Rejected by the score cutoff; no post-cutoff passage to assess.",
    "noanswer-champa-university": "The top passage discusses Champa asking a teacher/master and independence; it does not mention a university or graduation.",
    "noanswer-shak-nobel": "The top passages are Shakuntala poem text and do not mention a Nobel award or year.",
    "noanswer-ananda-publication": "The top passage is Ananda-Sataka verse; the next is Shakuntala publication data, not an Ananda-Sataka publication year.",
}


def _load_dataset() -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in DATASET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != 30 or sum(row["answerable"] for row in rows) != 24:
        raise ValueError("Expected the 30-item v2 dataset with 24 answerable questions")
    if sum(not row["answerable"] for row in rows) != 6:
        raise ValueError("Expected six unanswerable questions in the v2 dataset")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Evaluation question IDs must be unique")
    for row in rows:
        evidence = row["expected_evidence"]
        if not isinstance(evidence, list) or (row["answerable"] and not evidence):
            raise ValueError(f"Invalid expected evidence for {row['id']}")
        for item in evidence:
            if not isinstance(item.get("physical_page"), int) or item["physical_page"] < 1:
                raise ValueError(f"Invalid physical page label for {row['id']}")
    return rows


def _matches(result: RetrievalResult, evidence: dict[str, Any]) -> bool:
    """Use the existing evaluator rule: exact file/page and labeled chunk ID."""
    return (
        result.metadata.get("source_filename") == evidence.get("source_filename")
        and result.page == evidence.get("physical_page")
        and (
            evidence.get("chunk_index") is None
            or result.chunk_index == evidence.get("chunk_index")
        )
    )


def _rank(results: list[RetrievalResult], evidence: list[dict[str, Any]]) -> int | None:
    return next(
        (
            index
            for index, result in enumerate(results, start=1)
            if any(_matches(result, expected) for expected in evidence)
        ),
        None,
    )


def _metrics(ranks: list[int | None]) -> dict[str, Any]:
    denominator = len(ranks)
    if not denominator:
        return {
            "questions": 0,
            "recall_at_1": None,
            "recall_at_3": None,
            "recall_at_5": None,
            "recall_at_10": None,
            "mrr_at_10": None,
        }
    return {
        "questions": denominator,
        "recall_at_1": sum(rank is not None and rank <= 1 for rank in ranks) / denominator,
        "recall_at_3": sum(rank is not None and rank <= 3 for rank in ranks) / denominator,
        "recall_at_5": sum(rank is not None and rank <= 5 for rank in ranks) / denominator,
        "recall_at_10": sum(rank is not None and rank <= 10 for rank in ranks) / denominator,
        "mrr_at_10": sum(1 / rank for rank in ranks if rank is not None) / denominator,
    }


def _collection_fingerprint(client: QdrantClient, collection: str) -> tuple[int, int, str]:
    info = client.get_collection(collection)
    entries: list[tuple[str, str]] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=True,
        )
        for point in points:
            item = {
                "id": str(point.id),
                "vector": point.vector,
                "payload": point.payload or {},
            }
            encoded = json.dumps(
                item,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
            entries.append((str(point.id), hashlib.sha256(encoded).hexdigest()))
        if offset is None:
            break
    digest = hashlib.sha256()
    for point_id, point_hash in sorted(entries):
        digest.update((point_id + point_hash + "\n").encode("utf-8"))
    return info.points_count, info.config.params.vectors.size, digest.hexdigest()


def _snippet_normalize(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def _preflight_evidence(
    client: QdrantClient,
    config: QdrantConfig,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    points, _ = client.scroll(
        collection_name=config.collection_name,
        limit=1200,
        with_payload=True,
        with_vectors=False,
    )
    page_points: dict[tuple[str, int], list[Any]] = defaultdict(list)
    for point in points:
        metadata = (point.payload or {}).get("metadata") or {}
        page_points[(metadata.get("source_filename"), metadata.get("page"))].append(point)

    evidence_checks: list[dict[str, Any]] = []
    for row in rows:
        for evidence in row["expected_evidence"]:
            matches = [
                point
                for point in page_points.get(
                    (evidence["source_filename"], evidence["physical_page"]), []
                )
                if evidence.get("chunk_index") is None
                or (point.payload.get("metadata") or {}).get("chunk_index")
                == evidence["chunk_index"]
            ]
            found = any(
                _snippet_normalize(evidence["evidence"])
                in _snippet_normalize(point.payload.get("page_content", ""))
                for point in matches
            )
            evidence_checks.append(
                {
                    "question_id": row["id"],
                    "source_filename": evidence["source_filename"],
                    "physical_page": evidence["physical_page"],
                    "chunk_index": evidence.get("chunk_index"),
                    "snippet_found_in_labeled_chunk": found,
                }
            )

    corrections = []
    for correction in load_ocr_corrections():
        page = page_points.get((correction.source_filename, correction.physical_page), [])
        occurrence_count = sum(
            point.payload.get("page_content", "").count(correction.corrected_text)
            for point in page
        )
        if not occurrence_count:
            raise RuntimeError(f"Corrected OCR passage is missing: {correction.correction_id}")
        corrections.append(
            {
                "correction_id": correction.correction_id,
                "source_filename": correction.source_filename,
                "physical_page": correction.physical_page,
                "corrected_occurrences": occurrence_count,
                "indexed_point_ids": [str(point.id) for point in page],
            }
        )

    matched = sum(item["snippet_found_in_labeled_chunk"] for item in evidence_checks)
    return {
        "evidence_snippets_total": len(evidence_checks),
        "evidence_snippets_found": matched,
        "evidence_snippet_mismatches": [
            item for item in evidence_checks if not item["snippet_found_in_labeled_chunk"]
        ],
        "correction_pages": corrections,
    }


def _render_report(result: dict[str, Any]) -> str:
    summary = result["metrics"]
    lines = [
        "# Checkpoint 9B — Live Retrieval Evaluation",
        "",
        f"Run timestamp: {result['timestamp']}",
        f"Dataset: `{result['dataset']['path']}` (SHA-256 `{result['dataset']['sha256']}`)",
        f"Collection: `{result['config']['collection']}`; {result['config']['point_count']} points / {result['config']['vector_dimension']} dimensions",
        f"Embedding model: `{result['config']['embedding_model']}` on `{result['config']['device']}`",
        f"Settings: top-k={result['config']['top_k']}, minimum score={result['config']['minimum_score']}, lexical rerank weight={result['config']['lexical_rerank_weight']}",
        "",
        "## Fresh retrieval metrics",
        "",
        f"Answerable questions (n={summary['all_answerable']['questions']}): Recall@1 {summary['all_answerable']['recall_at_1']:.3f}, Recall@3 {summary['all_answerable']['recall_at_3']:.3f}, Recall@5 {summary['all_answerable']['recall_at_5']:.3f}, Recall@10 {summary['all_answerable']['recall_at_10']:.3f}, MRR@10 {summary['all_answerable']['mrr_at_10']:.3f}.",
        f"Latency for all 30 questions: median {summary['latency_seconds']['median']:.4f}s, mean {summary['latency_seconds']['mean']:.4f}s; query embedding median {summary['latency_seconds']['query_embedding_median']:.4f}s and Qdrant median {summary['latency_seconds']['qdrant_median']:.4f}s.",
        "",
        "## Per-document metrics",
        "",
        "| Source PDF | Questions | R@1 | R@3 | R@5 | R@10 | MRR@10 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for filename, metric in summary["per_document"].items():
        lines.append(
            f"| `{filename}` | {metric['questions']} | {metric['recall_at_1']:.3f} | {metric['recall_at_3']:.3f} | {metric['recall_at_5']:.3f} | {metric['recall_at_10']:.3f} | {metric['mrr_at_10']:.3f} |"
        )
    corrected = summary["corrected_ocr_questions"]
    corrected_metrics = summary["corrected_ocr_metrics"]
    lines += [
        "",
        "## Corrected OCR questions",
        "",
        f"Corrected-page subset (n={corrected_metrics['questions']}): Recall@1 {corrected_metrics['recall_at_1']:.3f}, Recall@3 {corrected_metrics['recall_at_3']:.3f}, Recall@5 {corrected_metrics['recall_at_5']:.3f}, Recall@10 {corrected_metrics['recall_at_10']:.3f}, MRR@10 {corrected_metrics['mrr_at_10']:.3f}.",
        "",
        "| Question | Source / physical page | Dense rank | Final rank | Retrieved after reranking |",
        "|---|---|---:|---:|---|",
    ]
    for item in corrected:
        pages = ", ".join(
            f"{e['source_filename']} p.{e['physical_page']}" for e in item["expected_evidence"]
        )
        lines.append(
            f"| `{item['question_id']}` | {pages} | {item['dense_relevant_rank'] or '—'} | {item['relevant_rank'] or '—'} | {'yes' if item['relevant_rank'] is not None else 'no'} |"
        )
    unanswerable = summary["unanswerable"]
    lines += [
        "",
        "## Unanswerable questions",
        "",
        f"The {unanswerable['questions']} labeled unanswerable questions had {unanswerable['threshold_rejected']} fully rejected by the {result['config']['minimum_score']} score cutoff. Top raw similarity scores: mean {unanswerable['top_score_mean']:.3f}, range {unanswerable['top_score_min']:.3f}–{unanswerable['top_score_max']:.3f}.",
        "",
        "| Question | Top raw score | Cutoff rejects all? | Retrieved result count |",
        "|---|---:|---|---:|",
    ]
    for item in unanswerable["items"]:
        lines.append(
            f"| `{item['question_id']}` | {item['top_raw_score'] if item['top_raw_score'] is not None else '—'} | {'yes' if item['threshold_rejects_all'] else 'no'} | {item['post_cutoff_result_count']} |"
        )
    lines += [
        "",
        "The dataset has no positive evidence labels for these questions, so their passages are not included in answerable relevance metrics.",
        "",
        "Manual review of the three cutoff-passing cases found that their retained passages do not answer the question: Champa's passage mentions a teacher/master but no university degree; the Shakuntala passages contain no Nobel information; and the Ananda-Sataka poem plus unrelated Shakuntala imprint do not provide Ananda-Sataka's first publication year.",
        "",
        "## Previous-result comparison",
        "",
        "| Evaluation | R@1 | R@3 | R@5 | R@10 | MRR@10 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, metric in result["comparison"].items():
        lines.append(
            f"| {name} | {metric['recall_at_1']:.3f} | {metric['recall_at_3']:.3f} | {metric['recall_at_5']:.3f} | {metric['recall_at_10']:.3f} | {metric['mrr_at_10']:.3f} |"
        )
    mismatches = result["preflight"]["evidence_snippet_mismatches"]
    lines += [
        "",
        "## Ground-truth and interpretation notes",
        "",
        f"Relevance uses the existing evaluator rule: exact `source_filename` and physical page, plus exact `chunk_index` when labeled. Evidence text is audited separately after NFC normalization and whitespace folding. {result['preflight']['evidence_snippets_found']}/{result['preflight']['evidence_snippets_total']} evidence snippets matched their labeled chunks; {len(mismatches)} did not. These mismatches can make metadata-based recall overstate exact text coverage.",
        "",
        "The previous Checkpoint 7 values are historical results, not fresh runs. Checkpoint 9 used saved candidate sets. Any difference here combines fresh query embeddings and candidate retrieval, the migrated OCR-corrected vectors, and this fixed production cutoff/reranker evaluation; it cannot isolate the causal effect of OCR correction.",
        "",
    ]
    if mismatches:
        lines.extend(
            [
                "Evidence-label snippet mismatches:",
                "",
                "| Question | Source PDF | Physical page | Chunk index |",
                "|---|---|---:|---:|",
            ]
        )
        lines.extend(
            f"| `{item['question_id']}` | `{item['source_filename']}` | {item['physical_page']} | {item['chunk_index']} |"
            for item in mismatches
        )
        lines.append("")
    lines.extend(["No generation model was called and Qdrant was read only.", ""])
    return "\n".join(lines)


def evaluate() -> dict[str, Any]:
    rows = _load_dataset()
    config = QdrantConfig.from_env()
    minimum_score = float(os.getenv("NEPRAG_RETRIEVAL_MIN_SCORE", "0.25"))
    lexical_weight = float(os.getenv("NEPRAG_RETRIEVAL_LEXICAL_WEIGHT", "0.20"))
    if not -1 <= minimum_score <= 1 or not math.isfinite(minimum_score):
        raise ValueError("Invalid production minimum score")
    if lexical_weight < 0 or not math.isfinite(lexical_weight):
        raise ValueError("Invalid production lexical rerank weight")

    client = QdrantClient(path=str(config.storage_path))
    try:
        if not client.collection_exists(config.collection_name):
            raise RuntimeError(f"Active Qdrant collection is missing: {config.collection_name}")
        collection = client.get_collection(config.collection_name)
        if collection.points_count != 1107:
            raise RuntimeError(f"Expected 1,107 active points, got {collection.points_count}")
        if collection.config.params.vectors.size != EMBEDDING_DIMENSION:
            raise RuntimeError("Active Qdrant dimension is not 768")
        legacy_count, legacy_dimension, legacy_fingerprint = _collection_fingerprint(
            client, "neprag_chunks"
        )
        if (legacy_count, legacy_dimension) != (153, 1024):
            raise RuntimeError("Legacy collection count or dimension changed")
        if legacy_fingerprint != LEGACY_FINGERPRINT_AFTER_MIGRATION:
            raise RuntimeError("Legacy collection fingerprint differs from Phase 3")
        evidence_preflight = _preflight_evidence(client, config, rows)

        model = load_embedding_model(EmbeddingConfig.from_env())
        tokenizer = get_embedding_tokenizer(model)
        probe = model.embed_query("नेपालको राजधानी काठमाडौं हो।")
        if len(probe) != EMBEDDING_DIMENSION:
            raise RuntimeError("Actual query embedding is not 768-dimensional")
        if any(not math.isfinite(float(value)) for value in probe):
            raise RuntimeError("Actual query embedding contains non-finite values")
        probe_norm = math.sqrt(sum(float(value) ** 2 for value in probe))
        if not math.isclose(probe_norm, 1.0, abs_tol=1e-4):
            raise RuntimeError(f"Actual query embedding is not normalized (norm={probe_norm})")

        corrections = load_ocr_corrections()
        results_by_id: dict[str, dict[str, Any]] = {}
        all_latencies: list[float] = []
        embedding_latencies: list[float] = []
        qdrant_latencies: list[float] = []
        rerank_latencies: list[float] = []

        for row in rows:
            stage_timings: dict[str, float] = {}
            start = perf_counter()
            dense = semantic_search(
                row["question"],
                client,
                model,
                top_k=TOP_K,
                minimum_score=None,
                config=config,
                timings=stage_timings,
            )
            candidates = [item for item in dense if item.score >= minimum_score]
            corrected = apply_retrieval_corrections(candidates, corrections)
            rerank_started = perf_counter()
            ranked = rerank_by_lexical_overlap(
                row["question"], corrected, weight=lexical_weight
            )
            rerank_seconds = perf_counter() - rerank_started
            wall_seconds = perf_counter() - start
            all_latencies.append(wall_seconds)
            embedding_latencies.append(stage_timings["query_embedding_seconds"])
            qdrant_latencies.append(stage_timings["qdrant_retrieval_seconds"])
            rerank_latencies.append(rerank_seconds)

            dense_rank = _rank(dense, row["expected_evidence"]) if row["answerable"] else None
            final_rank = _rank(ranked, row["expected_evidence"]) if row["answerable"] else None
            per_evidence = []
            for evidence in row["expected_evidence"]:
                per_evidence.append(
                    {
                        **evidence,
                        "dense_rank": _rank(dense, [evidence]),
                        "production_rank": _rank(ranked, [evidence]),
                    }
                )
            results_by_id[row["id"]] = {
                "question_id": row["id"],
                "question": row["question"],
                "category": row.get("category"),
                "answerable": row["answerable"],
                "expected_answer": row.get("expected_answer"),
                "expected_evidence": per_evidence,
                "dense_relevant_rank": dense_rank,
                "relevant_rank": final_rank,
                "retrieval_latency_seconds": wall_seconds,
                "query_embedding_seconds": stage_timings["query_embedding_seconds"],
                "qdrant_retrieval_seconds": stage_timings["qdrant_retrieval_seconds"],
                "lexical_rerank_seconds": rerank_seconds,
                "raw_top_score": dense[0].score if dense else None,
                "post_cutoff_result_count": len(ranked),
                "threshold_rejects_all": bool(dense) and not candidates,
                "top_results": [
                    {
                        "rank": index,
                        "source_filename": item.metadata.get("source_filename"),
                        "physical_page": item.page,
                        "chunk_index": item.chunk_index,
                        "point_id": item.point_id,
                        "similarity_score": item.score,
                        "matches_expected_evidence": any(
                            _matches(item, evidence) for evidence in row["expected_evidence"]
                        ),
                        "passage_preview": item.page_content[:260],
                    }
                    for index, item in enumerate(ranked, start=1)
                ],
            }

        answerable = [row for row in rows if row["answerable"]]
        ranks = [results_by_id[row["id"]]["relevant_rank"] for row in answerable]
        per_document: dict[str, Any] = {}
        for filename in sorted(
            {evidence["source_filename"] for row in answerable for evidence in row["expected_evidence"]}
        ):
            subset = [
                row
                for row in answerable
                if any(e["source_filename"] == filename for e in row["expected_evidence"])
            ]
            document_ranks = [
                _rank(
                    [
                        RetrievalResult(
                            page_content=entry["passage_preview"],
                            source=None,
                            page=entry["physical_page"],
                            printed_page=None,
                            chunk_index=entry["chunk_index"],
                            extraction_method=None,
                            extraction_quality=None,
                            review_required=None,
                            quality_flags=[],
                            score=entry["similarity_score"],
                            metadata={"source_filename": entry["source_filename"]},
                            point_id=entry["point_id"],
                        )
                        for entry in results_by_id[row["id"]]["top_results"]
                    ],
                    [e for e in row["expected_evidence"] if e["source_filename"] == filename],
                )
                for row in subset
            ]
            per_document[filename] = _metrics(document_ranks)

        correction_pages = {
            (item["source_filename"], item["physical_page"])
            for item in evidence_preflight["correction_pages"]
        }
        corrected_question_rows = [
            results_by_id[row["id"]]
            for row in answerable
            if any(
                (evidence["source_filename"], evidence["physical_page"]) in correction_pages
                for evidence in row["expected_evidence"]
            )
        ]
        unanswerable_rows = [
            results_by_id[row["id"]]
            for row in rows
            if not row["answerable"]
        ]
        unanswerable_scores = [
            item["raw_top_score"] for item in unanswerable_rows if item["raw_top_score"] is not None
        ]
        unanswerable = {
            "questions": len(unanswerable_rows),
            "threshold_rejected": sum(item["threshold_rejects_all"] for item in unanswerable_rows),
            "threshold_rejection_rate": sum(item["threshold_rejects_all"] for item in unanswerable_rows) / len(unanswerable_rows),
            "top_score_mean": statistics.mean(unanswerable_scores),
            "top_score_min": min(unanswerable_scores),
            "top_score_max": max(unanswerable_scores),
            "irrelevant_by_annotation": sum(bool(item["post_cutoff_result_count"]) for item in unanswerable_rows),
            "items": [
                {
                    "question_id": item["question_id"],
                    "question": item["question"],
                    "top_raw_score": item["raw_top_score"],
                    "threshold_rejects_all": item["threshold_rejects_all"],
                    "post_cutoff_result_count": item["post_cutoff_result_count"],
                    "top_results": item["top_results"][:3],
                    "manual_top_passage_assessment": UNANSWERABLE_REVIEW[item["question_id"]],
                }
                for item in unanswerable_rows
            ],
        }

        timestamp = datetime.now(ZoneInfo("Asia/Kathmandu")).isoformat()
        dataset_hash = hashlib.sha256(DATASET.read_bytes()).hexdigest()
        result = {
            "timestamp": timestamp,
            "dataset": {
                "path": str(DATASET.relative_to(ROOT)),
                "sha256": dataset_hash,
                "questions": len(rows),
                "answerable": len(answerable),
                "unanswerable": len(unanswerable_rows),
            },
            "config": {
                "collection": config.collection_name,
                "point_count": collection.points_count,
                "vector_dimension": EMBEDDING_DIMENSION,
                "embedding_model": model.model_name,
                "device": str(model._client.device),
                "tokenizer": type(tokenizer).__name__,
                "max_sequence_length": MAX_SEQUENCE_LENGTH,
                "query_probe_dimension": len(probe),
                "query_probe_norm": probe_norm,
                "top_k": TOP_K,
                "minimum_score": minimum_score,
                "lexical_rerank_weight": lexical_weight,
                "legacy_collection": {
                    "name": "neprag_chunks",
                    "point_count": legacy_count,
                    "vector_dimension": legacy_dimension,
                    "fingerprint": legacy_fingerprint,
                },
            },
            "preflight": evidence_preflight,
            "metrics": {
                "all_answerable": _metrics(ranks),
                "per_document": per_document,
                "corrected_ocr_metrics": _metrics(
                    [item["relevant_rank"] for item in corrected_question_rows]
                ),
                "corrected_ocr_questions": corrected_question_rows,
                "unanswerable": unanswerable,
                "latency_seconds": {
                    "mean": statistics.mean(all_latencies),
                    "median": statistics.median(all_latencies),
                    "query_embedding_mean": statistics.mean(embedding_latencies),
                    "query_embedding_median": statistics.median(embedding_latencies),
                    "qdrant_mean": statistics.mean(qdrant_latencies),
                    "qdrant_median": statistics.median(qdrant_latencies),
                    "lexical_rerank_mean": statistics.mean(rerank_latencies),
                    "lexical_rerank_median": statistics.median(rerank_latencies),
                },
            },
            "comparison": {
                "Checkpoint 7 dense before lexical reranking": {
                    "recall_at_1": 0.333,
                    "recall_at_3": 0.417,
                    "recall_at_5": 0.458,
                    "recall_at_10": 0.625,
                    "mrr_at_10": 0.411,
                },
                "Checkpoint 7 after lexical reranking": {
                    "recall_at_1": 0.542,
                    "recall_at_3": 0.625,
                    "recall_at_5": 0.625,
                    "recall_at_10": 0.625,
                    "mrr_at_10": 0.569,
                },
                "Checkpoint 9 offline saved-candidate evaluation": {
                    "recall_at_1": 0.542,
                    "recall_at_3": 0.625,
                    "recall_at_5": 0.625,
                    "recall_at_10": 0.625,
                    "mrr_at_10": 0.569,
                },
            },
            "items": [results_by_id[row["id"]] for row in rows],
        }
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_PATH.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        REPORT_PATH.write_text(_render_report(result), encoding="utf-8")
        return result
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    result = evaluate()
    print(json.dumps({"results": str(RESULTS_PATH), "report": str(REPORT_PATH), "metrics": result["metrics"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
