"""Run a small sequential Gemma live sample through the existing FastAPI /chat route.

This is a smoke/diagnostic sample, not a representative quality benchmark.
It only reads the reviewed dataset and API; it never writes to Qdrant or
changes retrieval settings.
"""

from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx


ROOT = Path(__file__).resolve().parents[2]
RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
DATASET = ROOT / "evals" / "datasets" / "retrieval_phase2.jsonl"
DEFAULT_IDS = (
    "champa-grandfather",
    "shakuntala-dream-setting",
    "munamadan-muna-separation-fear",
    "munamadan-journey-and-wait-multi",
    "external-2024-olympics",
)
RESULTS = ROOT / "evals" / "results" / "generation" / f"gemma4_e4b_live_sample_{RUN_ID}.json"
REPORT = ROOT / "evals" / "reports" / "generation" / f"gemma4_e4b_live_sample_{RUN_ID}_report.md"


def load_items(path: Path, requested_ids: tuple[str, ...]) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {row.get("id"): row for row in rows}
    missing = [item_id for item_id in requested_ids if item_id not in by_id]
    if missing:
        raise ValueError(f"Dataset is missing requested IDs: {missing}")
    return [by_id[item_id] for item_id in requested_ids]


def _matches_expected_reference(
    references: list[dict[str, Any]], evidence: list[dict[str, Any]]
) -> bool:
    expected = {
        (item.get("source_filename"), item.get("physical_page"), item.get("chunk_index"))
        for item in evidence
    }
    return any(
        (item.get("source_filename"), item.get("physical_page"), item.get("chunk_index")) in expected
        for item in references
    )


def _portable_references(references: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Avoid recording machine-specific absolute PDF paths in shareable results."""
    portable: list[dict[str, Any]] = []
    for reference in references:
        item = dict(reference)
        filename = item.get("source_filename")
        if filename:
            item["source"] = f"data/raw/{filename}"
        elif item.get("source"):
            item["source"] = Path(str(item["source"])).name
        portable.append(item)
    return portable


def run(api_url: str, timeout: float, requested_ids: tuple[str, ...]) -> dict[str, Any]:
    items = load_items(DATASET, requested_ids)
    base_url = api_url.rstrip("/")
    rows: list[dict[str, Any]] = []
    latencies: list[float] = []

    with httpx.Client(timeout=timeout) as client:
        health = client.get(f"{base_url}/health")
        health.raise_for_status()
        health_body = health.json()
        if health_body.get("generation_status") != "available":
            raise RuntimeError(f"Gemma/Ollama is not ready: {health_body}")
        documents_response = client.get(f"{base_url}/documents")
        documents_response.raise_for_status()
        documents = documents_response.json().get("documents", [])
        known_filenames = {item.get("filename") for item in documents}

        for item in items:
            expected_evidence = item.get("expected_evidence", [])
            expected_sources = {entry.get("source_filename") for entry in expected_evidence}
            missing_sources = expected_sources - known_filenames
            if missing_sources:
                raise RuntimeError(
                    f"Question {item['id']!r} references documents not indexed: {sorted(missing_sources)}"
                )

            started = perf_counter()
            response = client.post(
                f"{base_url}/chat", json={"question": item["question"]}
            )
            elapsed = perf_counter() - started
            response.raise_for_status()
            body = response.json()
            latencies.append(elapsed)
            references = body.get("source_references", [])
            citations = body.get("citations", [])
            rows.append(
                {
                    "id": item["id"],
                    "question": item["question"],
                    "question_class": item["question_class"],
                    "expected_behavior": item["expected_behavior"],
                    "expected_answer": item.get("expected_answer"),
                    "expected_evidence": expected_evidence,
                    "answer": body.get("answer"),
                    "model_name": body.get("model_name"),
                    "citations": _portable_references(citations),
                    "source_references": _portable_references(references),
                    "expected_evidence_reference_retrieved": _matches_expected_reference(
                        references, expected_evidence
                    ),
                    "expected_evidence_cited": _matches_expected_reference(
                        citations, expected_evidence
                    ),
                    "latency_seconds": elapsed,
                    "response_metadata": body.get("response_metadata", {}),
                    "retrieval_metadata": body.get("retrieval_metadata", {}),
                }
            )

    answerable = [row for row in rows if row["question_class"] == "answerable"]
    unanswerable = [row for row in rows if row["question_class"] == "unanswerable"]
    data = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_type": "small_live_gemma_smoke_sample",
        "api_url": base_url,
        "model_name": "gemma4:e4b",
        "runtime": "Ollama / LangChain ChatOllama",
        "dataset": str(DATASET.relative_to(ROOT)),
        "evaluation_method": "Sequential actual FastAPI /chat requests; source/page/chunk references compared with reviewed expected evidence; answer quality requires human review.",
        "counts": {
            "total": len(rows),
            "answerable": len(answerable),
            "unanswerable": len(unanswerable),
            "answerable_expected_passage_retrieved": sum(
                row["expected_evidence_reference_retrieved"] for row in answerable
            ),
            "answerable_expected_passage_cited": sum(
                row["expected_evidence_cited"] for row in answerable
            ),
        },
        "latency_seconds": {
            "mean": statistics.mean(latencies),
            "median": statistics.median(latencies),
            "min": min(latencies),
            "max": max(latencies),
        },
        "results": rows,
        "limitations": [
            "This five-question sample is a diagnostic smoke test, not a representative benchmark.",
            "The API returns citation metadata but not the final rendered context text; the stored expected passages are ground-truth references, not claims about verbatim model context.",
            "Answer correctness and citation entailment require human review of each answer and its cited page.",
        ],
    }
    return data


def write_report(data: dict[str, Any], path: Path) -> None:
    lines = [
        "# Gemma 4 E4B Live RAG Smoke Sample",
        "",
        f"- Run time (UTC): `{data['generated_at_utc']}`",
        f"- Endpoint: `{data['api_url']}/chat`",
        f"- Model/runtime: `{data['model_name']}` through {data['runtime']}",
        f"- Dataset: `{data['dataset']}`",
        f"- Questions: {data['counts']['total']} ({data['counts']['answerable']} answerable, {data['counts']['unanswerable']} unanswerable)",
        f"- Latency: median `{data['latency_seconds']['median']:.2f}s`, mean `{data['latency_seconds']['mean']:.2f}s`, range `{data['latency_seconds']['min']:.2f}–{data['latency_seconds']['max']:.2f}s`",
        "",
        "This is a small live integration sample, not a model-quality score. The API response includes cited source metadata but not the rendered evidence text, so answer correctness and citation entailment require manual checking against the expected source passage.",
        "",
    ]
    for row in data["results"]:
        refs = ", ".join(
            f"{ref.get('source_filename')} p.{ref.get('physical_page')} chunk {ref.get('chunk_index')}"
            for ref in row["citations"]
        ) or "none"
        context_refs = ", ".join(
            f"{ref.get('source_filename')} p.{ref.get('physical_page')} chunk {ref.get('chunk_index')}"
            for ref in row["source_references"]
        ) or "none"
        expected = row.get("expected_answer") or "abstain"
        lines.extend(
            [
                f"## {row['id']}",
                "",
                f"- Question: {row['question']}",
                f"- Expected: {expected}",
                f"- Answer: {row['answer']}",
                f"- Citation(s): {refs}",
                f"- Context source reference(s): {context_refs}",
                f"- Expected evidence retrieved/cited: {row['expected_evidence_reference_retrieved']}/{row['expected_evidence_cited']}",
                f"- Latency: {row['latency_seconds']:.2f}s",
                "",
            ]
        )
    lines.extend(["## Limitations", ""])
    lines.extend(f"- {limitation}" for limitation in data["limitations"])
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--ids", nargs="+", default=list(DEFAULT_IDS))
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    for path in (args.output, args.report):
        if path.exists():
            parser.error(f"Refusing to overwrite existing evaluation artifact: {path}")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    data = run(args.api_url, args.timeout, tuple(args.ids))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(data, args.report)
    print(json.dumps({"results": str(args.output), "report": str(args.report), **data["counts"], **data["latency_seconds"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
