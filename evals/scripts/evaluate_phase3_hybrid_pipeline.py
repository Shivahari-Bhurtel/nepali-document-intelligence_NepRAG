"""Read-only 73-question evaluation of NepRAG's integrated dense/BM25 path."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qdrant_client import QdrantClient

from neprag.embedding import EmbeddingConfig, _select_device, load_embedding_model
from neprag.pipeline import _compact_retrieved_context, _search_question_and_clauses
from neprag.qdrant_store import QdrantConfig
from neprag.retrieval import RetrievalResult, build_sparse_retrieval_index


DATASET = ROOT / "evals/datasets/retrieval_phase2.jsonl"


def _read_rows() -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in DATASET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != 73:
        raise RuntimeError(f"Expected the reviewed 73-question dataset, got {len(rows)}")
    return rows


def _relevant(result: RetrievalResult, labels: list[dict[str, Any]]) -> bool:
    for label in labels:
        if result.point_id == label.get("passage_id"):
            return True
        if (
            result.metadata.get("source_filename") == label.get("source_filename")
            and result.page == label.get("physical_page")
            and (label.get("chunk_index") is None or result.chunk_index == label["chunk_index"])
        ):
            return True
    return False


def _summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "median": None, "p95": None}
    ordered = sorted(values)
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p95": ordered[min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))],
    }


def evaluate(storage_path: Path) -> dict[str, Any]:
    rows = _read_rows()
    qdrant = QdrantConfig(storage_path=storage_path)
    client = QdrantClient(path=str(storage_path))
    try:
        collection = client.get_collection(qdrant.collection_name)
        dimension = collection.config.params.vectors.size
        if dimension != 768:
            raise RuntimeError(f"Expected 768 dimensions; found {dimension}")
        point_count = collection.points_count
        embed_config = EmbeddingConfig.from_env()
        model_started = perf_counter()
        model = load_embedding_model(embed_config)
        model_load_seconds = perf_counter() - model_started
        sparse = build_sparse_retrieval_index(client, qdrant)
        question_rows: list[dict[str, Any]] = []
        retrieval_latencies: list[float] = []
        answerable = [row for row in rows if row["question_class"] == "answerable"]
        by_source: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            timings: dict[str, float] = {}
            started = perf_counter()
            results, query_count, clauses = _search_question_and_clauses(
                row["question"], client, model,
                top_k=10, minimum_score=0.25, source=None,
                page_number_hint=None, config=qdrant, timings=timings,
                sparse_index=sparse,
            )
            latency = perf_counter() - started
            retrieval_latencies.append(latency)
            context = _compact_retrieved_context(
                row["question"], results, clause_rankings=clauses
            )
            labels = row.get("expected_evidence", [])
            ranks = {
                label.get("passage_id"): next(
                    (rank for rank, result in enumerate(results, 1) if _relevant(result, [label])),
                    None,
                )
                for label in labels
            }
            relevant_in_context = [
                label.get("passage_id")
                for label in labels
                if any(_relevant(result, [label]) for result in context)
            ]
            detail = {
                "id": row["id"],
                "split": row["split"],
                "question_class": row["question_class"],
                "question": row["question"],
                "expected_evidence": labels,
                "expected_passage_ranks": ranks,
                "retrieved_point_ids_top_50": [result.point_id for result in results[:50]],
                "context_point_ids": [result.point_id for result in context],
                "context_pages": [
                    {"source_filename": item.metadata.get("source_filename"), "physical_page": item.page, "chunk_index": item.chunk_index}
                    for item in context
                ],
                "expected_passage_ids_in_context": relevant_in_context,
                "all_expected_passages_in_context": bool(labels) and len(relevant_in_context) == len(labels),
                "any_expected_passage_in_context": bool(relevant_in_context),
                "query_count": query_count,
                "stage_timings_seconds": timings,
                "retrieval_seconds": latency,
            }
            question_rows.append(detail)
            for source_name in {label.get("source_filename", "unknown") for label in labels}:
                by_source.setdefault(source_name, []).append(detail)

        metrics: dict[str, Any] = {}
        for split in ("all", "development", "heldout"):
            subset = [
                item for item in question_rows
                if item["question_class"] == "answerable"
                and (split == "all" or item["split"] == split)
            ]
            if not subset:
                continue
            block: dict[str, Any] = {"questions": len(subset)}
            for k in (1, 3, 5, 10, 20):
                block[f"recall_at_{k}"] = sum(
                    any(rank is not None and rank <= k for rank in item["expected_passage_ranks"].values())
                    for item in subset
                ) / len(subset)
            reciprocals = []
            for item in subset:
                found = [rank for rank in item["expected_passage_ranks"].values() if rank is not None and rank <= 20]
                reciprocals.append(1 / min(found) if found else 0.0)
            block["mrr_at_20"] = statistics.fmean(reciprocals)
            block["full_evidence_context_rate"] = statistics.fmean(
                float(item["all_expected_passages_in_context"]) for item in subset
            )
            block["any_evidence_context_rate"] = statistics.fmean(
                float(item["any_expected_passage_in_context"]) for item in subset
            )
            metrics[split] = block

        source_metrics = {}
        for source, details in by_source.items():
            subset = [item for item in details if item["question_class"] == "answerable"]
            if subset:
                source_metrics[source] = {
                    "questions": len(subset),
                    "recall_at_10": statistics.fmean(
                        float(any(rank is not None and rank <= 10 for rank in item["expected_passage_ranks"].values()))
                        for item in subset
                    ),
                    "full_evidence_context_rate": statistics.fmean(
                        float(item["all_expected_passages_in_context"]) for item in subset
                    ),
                }
        unanswerable = [item for item in question_rows if item["question_class"] == "unanswerable"]
        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": str(DATASET.relative_to(ROOT)),
            "dataset_question_count": len(rows),
            "answerable_question_count": len(answerable),
            "unanswerable_question_count": len(unanswerable),
            "collection": qdrant.collection_name,
            "collection_points": point_count,
            "vector_dimension": dimension,
            "embedding_model": embed_config.model_name,
            "device_used": _select_device(embed_config.device),
            "embedding_model_load_seconds": model_load_seconds,
            "current_settings": {"dense_top_k": 10, "dense_minimum_score": 0.25, "dense_rrf_weight": 0.25, "bm25_rrf_weight": 0.75, "bm25_candidate_limit": 20},
            "metrics": metrics,
            "per_source": source_metrics,
            "unanswerable_context_count": sum(bool(item["context_point_ids"]) for item in unanswerable),
            "unanswerable_questions": [
                {"id": item["id"], "context_pages": item["context_pages"], "context_count": len(item["context_point_ids"]), "retrieval_seconds": item["retrieval_seconds"]}
                for item in unanswerable
            ],
            "retrieval_latency_seconds": _summary(retrieval_latencies),
            "questions": question_rows,
            "limitations": [
                "This is a retrieval/context evaluation, not answer correctness or faithfulness validation.",
                "The local embedding runtime used for the run is recorded above; production hardware may differ.",
                "Dataset labels remain a reviewed convenience sample from three books, not evidence of broad-domain generality.",
            ],
        }
    finally:
        client.close()


def render_report(result: dict[str, Any]) -> str:
    lines = [
        "# Phase 3 Integrated Hybrid Retrieval Evaluation",
        "",
        f"- Timestamp: `{result['timestamp_utc']}`",
        f"- Dataset: `{result['dataset']}`; {result['dataset_question_count']} questions ({result['answerable_question_count']} answerable, {result['unanswerable_question_count']} unanswerable)",
        f"- Collection snapshot: `{result['collection']}`; {result['collection_points']} points; {result['vector_dimension']} dimensions",
        f"- Embedding: `{result['embedding_model']}`; runtime device `{result['device_used']}`; model load {result['embedding_model_load_seconds']:.3f}s",
        f"- Settings: `{json.dumps(result['current_settings'], sort_keys=True)}`",
        f"- Unanswerable cases with any selected context: {result['unanswerable_context_count']}/{result['unanswerable_question_count']}",
        "",
        "Retrieval relevance matches exact expected point IDs when available, otherwise source filename, physical page and labeled chunk index. Full evidence context rate requires every labeled passage to survive the final context compactor.",
        "",
        "| Split | Questions | R@1 | R@5 | R@10 | MRR@20 | All evidence in context | Any evidence in context |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split, values in result["metrics"].items():
        lines.append(
            f"| {split} | {values['questions']} | {values['recall_at_1']:.3f} | {values['recall_at_5']:.3f} | {values['recall_at_10']:.3f} | {values['mrr_at_20']:.3f} | {values['full_evidence_context_rate']:.3f} | {values['any_evidence_context_rate']:.3f} |"
        )
    lines += ["", "## Per-source results", "", "| Source | Questions | R@10 | All evidence in context |", "|---|---:|---:|---:|"]
    for source, values in result["per_source"].items():
        lines.append(f"| `{source}` | {values['questions']} | {values['recall_at_10']:.3f} | {values['full_evidence_context_rate']:.3f} |")
    latency = result["retrieval_latency_seconds"]
    lines += [
        "", "## Latency", "",
        f"- Retrieval mean/median/p95: {latency['mean']:.4f}s / {latency['median']:.4f}s / {latency['p95']:.4f}s",
        "- The evaluator did not invoke generation; end-to-end latency is reported separately for the priority-zero live `/chat` check.",
        "", "## Limits", "",
        *[f"- {item}" for item in result["limitations"]], "",
        "The Qdrant snapshot is read-only for this evaluation; no vectors or production settings were changed.",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--storage-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / f"evals/results/retrieval/phase3_hybrid_pipeline_{RUN_ID}_results.json")
    parser.add_argument("--report", type=Path, default=ROOT / f"evals/reports/retrieval/phase3_hybrid_pipeline_{RUN_ID}_report.md")
    args = parser.parse_args()
    for path in (args.output, args.report):
        if path.exists():
            parser.error(f"Refusing to overwrite existing evaluation artifact: {path}")
    result = evaluate(args.storage_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.report.write_text(render_report(result), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "report": str(args.report), "metrics": result["metrics"], "latency": result["retrieval_latency_seconds"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
