"""Reproduce the Phase 3 Muna Madan multi-part retrieval failure.

This experiment only reads an isolated Qdrant snapshot. It records dense,
BM25, RRF and current production hybrid rankings, plus the passages selected
for the final context. It does not alter vectors or retrieval settings.
"""

from __future__ import annotations

import argparse
import json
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

from neprag.embedding import EmbeddingConfig, load_embedding_model
from neprag.pipeline import _compact_retrieved_context, _search_question_and_clauses
from neprag.qdrant_store import QdrantConfig
from neprag.retrieval import RetrievalResult, semantic_search, sparse_search
from neprag.sparse_retrieval import SparseRetrievalIndex, reciprocal_rank_fusion


DATASET = ROOT / "evals/datasets/retrieval_phase2.jsonl"
QUESTION_ID = "munamadan-journey-and-wait-multi"
EXPECTED_IDS = (
    "c2844872-d51e-541e-929a-35bf486e9c6b",
    "9d8eab30-4a72-5aa0-b4d4-ba66443605db",
)


def _as_dict(result: RetrievalResult, *, rank: int) -> dict[str, Any]:
    return {
        "rank": rank,
        "point_id": result.point_id,
        "source_filename": result.metadata.get("source_filename"),
        "physical_page": result.page,
        "chunk_index": result.chunk_index,
        "score": result.score,
        "fusion_score": result.metadata.get("_retrieval_fusion_score"),
        "sparse_score": result.metadata.get("_retrieval_sparse_score"),
        "passage": result.page_content,
    }


def _get_question() -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in DATASET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return next(row for row in rows if row["id"] == QUESTION_ID)


def evaluate(storage_path: Path) -> dict[str, Any]:
    row = _get_question()
    qdrant_config = QdrantConfig(storage_path=storage_path)
    client = QdrantClient(path=str(storage_path))
    try:
        info = client.get_collection(qdrant_config.collection_name)
        dimension = info.config.params.vectors.size
        if dimension != 768:
            raise RuntimeError(f"Expected 768-dimensional collection, found {dimension}")

        points: list[Any] = []
        offset: Any = None
        while True:
            page, offset = client.scroll(
                collection_name=qdrant_config.collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            points.extend(page)
            if offset is None:
                break
        passages: list[str] = []
        point_ids: list[str] = []
        by_id: dict[str, RetrievalResult] = {}
        for point in points:
            payload = point.payload or {}
            text = payload.get("page_content")
            if not isinstance(text, str) or not text.strip():
                continue
            metadata = payload.get("metadata") or {}
            result = RetrievalResult(
                page_content=text,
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
            point_ids.append(result.point_id)
            passages.append(text)
            by_id[result.point_id] = result

        sparse_index = SparseRetrievalIndex(point_ids, passages)
        model_started = perf_counter()
        model = load_embedding_model(EmbeddingConfig.from_env())
        model_load_seconds = perf_counter() - model_started
        query = row["question"]
        clauses: list[str] = []
        from neprag.retrieval import split_multi_part_query

        clauses = list(split_multi_part_query(query))
        queries = [query, *clauses]
        query_traces: list[dict[str, Any]] = []
        for text in queries:
            timings: dict[str, float] = {}
            dense = semantic_search(
                text,
                client,
                model,
                top_k=50,
                minimum_score=None,
                config=qdrant_config,
                timings=timings,
            )
            sparse_timings: dict[str, float] = {}
            sparse = sparse_search(
                text,
                client,
                sparse_index,
                top_k=50,
                config=qdrant_config,
                timings=sparse_timings,
            )
            dense_ids = [item.point_id for item in dense]
            sparse_ids = [item.point_id for item in sparse]
            rrf_ids = reciprocal_rank_fusion(
                [dense_ids, sparse_ids], weights=(0.25, 0.75), rank_constant=60
            )
            rrf_results: list[RetrievalResult] = []
            for point_id, fusion_score in rrf_ids:
                candidate = by_id[point_id]
                metadata = dict(candidate.metadata)
                metadata["_retrieval_fusion_score"] = fusion_score
                sparse_match = next((item for item in sparse if item.point_id == point_id), None)
                if sparse_match:
                    metadata["_retrieval_sparse_score"] = sparse_match.metadata.get("_retrieval_sparse_score")
                rrf_results.append(
                    RetrievalResult(**{**candidate.__dict__, "metadata": metadata})
                )
            expected_ranks = {
                label["passage_id"]: {
                    "dense": next((i for i, item in enumerate(dense, 1) if item.point_id == label["passage_id"]), None),
                    "bm25": next((i for i, item in enumerate(sparse, 1) if item.point_id == label["passage_id"]), None),
                    "rrf": next((i for i, item in enumerate(rrf_results, 1) if item.point_id == label["passage_id"]), None),
                }
                for label in row["expected_evidence"]
            }
            query_traces.append({
                "query": text,
                "dense_top_50": [_as_dict(item, rank=i) for i, item in enumerate(dense, 1)],
                "bm25_top_50": [_as_dict(item, rank=i) for i, item in enumerate(sparse, 1)],
                "rrf_top_50": [_as_dict(item, rank=i) for i, item in enumerate(rrf_results[:50], 1)],
                "expected_passage_ranks": expected_ranks,
                "timings_seconds": {**timings, **sparse_timings},
            })

        pipeline_timings: dict[str, float] = {}
        production_hybrid, query_count, clause_rankings = _search_question_and_clauses(
            query,
            client,
            model,
            top_k=10,
            minimum_score=0.25,
            source=None,
            page_number_hint=None,
            config=qdrant_config,
            timings=pipeline_timings,
            sparse_index=sparse_index,
        )
        final_context = _compact_retrieved_context(
            query,
            production_hybrid,
            clause_rankings=clause_rankings,
        )
        pre_clause_current = _compact_retrieved_context(query, production_hybrid)
        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": str(DATASET.relative_to(ROOT)),
            "dataset_question_id": row["id"],
            "question": query,
            "expected_answer": row["expected_answer"],
            "expected_evidence": row["expected_evidence"],
            "collection": qdrant_config.collection_name,
            "collection_point_count": len(points),
            "vector_dimension": dimension,
            "embedding_model": EmbeddingConfig.from_env().model_name,
            "embedding_device": EmbeddingConfig.from_env().device,
            "embedding_model_load_seconds": model_load_seconds,
            "query_count": query_count,
            "clauses": clauses,
            "per_query_traces": query_traces,
            "production_hybrid_top_30": [
                _as_dict(item, rank=i) for i, item in enumerate(production_hybrid[:30], 1)
            ],
            "context_before_clause_coverage": [_as_dict(item, rank=i) for i, item in enumerate(pre_clause_current, 1)],
            "context_after_clause_coverage": [_as_dict(item, rank=i) for i, item in enumerate(final_context, 1)],
            "all_expected_in_final_context": all(
                any(item.point_id == passage_id for item in final_context)
                for passage_id in EXPECTED_IDS
            ),
            "pipeline_timings_seconds": pipeline_timings,
        }
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--storage-path", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / f"evals/results/retrieval/phase3_priority_zero_{RUN_ID}_results.json",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Refusing to overwrite existing evaluation artifact: {args.output}")
    result = evaluate(args.storage_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "question_id": result["dataset_question_id"],
        "all_expected_in_final_context": result["all_expected_in_final_context"],
        "context_before": [item["point_id"] for item in result["context_before_clause_coverage"]],
        "context_after": [item["point_id"] for item in result["context_after_clause_coverage"]],
        "collection_point_count": result["collection_point_count"],
        "embedding_model_load_seconds": result["embedding_model_load_seconds"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
