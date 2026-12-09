# Phase 3 Integrated Hybrid Retrieval Evaluation

- Timestamp: `2026-12-09T10:50:45.080745+00:00`
- Dataset: `evals/datasets/retrieval_phase2.jsonl`; 73 questions (53 answerable, 20 unanswerable)
- Collection snapshot: `neprag_chunks_nepali_v1`; 950 points; 768 dimensions
- Embedding: `premmm/nepali-embedder-v1`; runtime device `cpu`; model load 2.476s
- Settings: `{"bm25_candidate_limit": 20, "bm25_rrf_weight": 0.75, "dense_minimum_score": 0.25, "dense_rrf_weight": 0.25, "dense_top_k": 10}`
- Unanswerable cases with any selected context: 18/20

Retrieval relevance matches exact expected point IDs when available, otherwise source filename, physical page and labeled chunk index. Full evidence context rate requires every labeled passage to survive the final context compactor.

| Split | Questions | R@1 | R@5 | R@10 | MRR@20 | All evidence in context | Any evidence in context |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 53 | 0.434 | 0.698 | 0.736 | 0.539 | 0.434 | 0.434 |
| development | 40 | 0.425 | 0.700 | 0.750 | 0.531 | 0.450 | 0.450 |
| heldout | 13 | 0.462 | 0.692 | 0.692 | 0.562 | 0.385 | 0.385 |

## Per-source results

| Source | Questions | R@10 | All evidence in context |
|---|---:|---:|---:|
| `champa_print.pdf` | 23 | 0.913 | 0.522 |
| `LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf` | 15 | 0.400 | 0.267 |
| `munamadan.pdf` | 15 | 0.800 | 0.467 |

## Latency

- Retrieval mean/median/p95: 0.1416s / 0.1233s / 0.3724s
- The evaluator did not invoke generation; end-to-end latency is reported separately for the priority-zero live `/chat` check.

## Limits

- This is a retrieval/context evaluation, not answer correctness or faithfulness validation.
- The local embedding runtime used for the run is recorded above; production hardware may differ.
- Dataset labels remain a reviewed convenience sample from three books, not evidence of broad-domain generality.

The Qdrant snapshot is read-only for this evaluation; no vectors or production settings were changed.