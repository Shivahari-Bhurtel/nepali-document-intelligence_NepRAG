"""Run the small Nepali QA benchmark against an existing NepRAG API."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_DATASET = _PROJECT_ROOT / "evals" / "datasets" / "nepali_qa.jsonl"


def _request_json(url: str, *, payload: dict[str, Any] | None = None, timeout: float) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _load_dataset(path: Path) -> list[dict[str, Any]]:
    items = []
    with path.open(encoding="utf-8") as dataset:
        for line_number, line in enumerate(dataset, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from error
            required = {
                "id",
                "question",
                "expected_answer",
                "source_filename",
                "expected_page",
                "expected_chunk_index",
                "evidence",
            }
            if not isinstance(item, dict) or not required.issubset(item):
                raise ValueError(f"Missing benchmark fields on line {line_number} of {path}")
            items.append(item)
    if not items:
        raise ValueError(f"Benchmark dataset is empty: {path}")
    return items


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def _retrieval_hit(
    source_references: list[dict[str, Any]],
    *,
    expected_page: int,
    expected_chunk_index: int,
) -> bool:
    return any(
        reference.get("physical_page") == expected_page
        and reference.get("chunk_index") == expected_chunk_index
        for reference in source_references
    )


def _citations_match_sources(
    citations: list[dict[str, Any]], source_references: list[dict[str, Any]]
) -> bool:
    """Check that answer citations map to an exact retrieved source/page pair."""
    references = {
        item.get("reference_id"): (item.get("source"), item.get("physical_page"))
        for item in source_references
        if item.get("reference_id") is not None
    }
    return bool(citations) and all(
        item.get("reference_id") in references
        and (
            item.get("source"),
            item.get("physical_page"),
        )
        == references[item.get("reference_id")]
        for item in citations
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--dataset", type=Path, default=_DEFAULT_DATASET)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    base_url = args.api_url.rstrip("/")
    try:
        documents_response = _request_json(
            f"{base_url}/documents",
            timeout=args.timeout,
        )
        indexed_documents = documents_response.get("documents", [])
        items = _load_dataset(args.dataset)
    except (OSError, URLError, ValueError) as error:
        parser.error(str(error))

    sources_by_filename: dict[str, list[str]] = {}
    for document in indexed_documents:
        filename = document.get("filename")
        source = document.get("source")
        if filename and source:
            sources_by_filename.setdefault(filename, []).append(source)

    elapsed_values = []
    hits = 0
    citation_valid_count = 0
    for item in items:
        sources = sources_by_filename.get(item["source_filename"], [])
        if len(sources) != 1:
            parser.error(
                f"Expected exactly one indexed document named "
                f"{item['source_filename']!r}; found {len(sources)}. "
                "This runner does not upload or index documents."
            )

        started = time.perf_counter()
        try:
            response = _request_json(
                f"{base_url}/chat",
                payload={"question": item["question"], "source": sources[0]},
                timeout=args.timeout,
            )
        except (OSError, URLError, ValueError) as error:
            parser.error(f"Benchmark item {item['id']!r} failed: {error}")
        elapsed = time.perf_counter() - started
        elapsed_values.append(elapsed)

        retrieval_hit = _retrieval_hit(
            response.get("source_references", []),
            expected_page=item["expected_page"],
            expected_chunk_index=item["expected_chunk_index"],
        )
        hits += int(retrieval_hit)
        citation_valid = _citations_match_sources(
            response.get("citations", []), response.get("source_references", [])
        )
        citation_valid_count += int(citation_valid)
        print(
            json.dumps(
                {
                    "id": item["id"],
                    "wall_seconds": elapsed,
                    "retrieval_hit": retrieval_hit,
                    "citations_match_retrieved_sources": citation_valid,
                    "model_name": response.get("model_name"),
                    "expected_answer": item["expected_answer"],
                    "answer": response.get("answer", ""),
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )

    print(
        json.dumps(
            {
                "items": len(items),
                "retrieval_hits": hits,
                "retrieval_hit_rate": hits / len(items),
                "citations_match_retrieved_sources": citation_valid_count,
                "citation_validity_rate": citation_valid_count / len(items),
                "wall_seconds_p50": statistics.median(elapsed_values),
                "wall_seconds_p95": _percentile(elapsed_values, 0.95),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
