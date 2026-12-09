# NepRAG Phase 2 Retrieval Evaluation

- Run timestamp: `2026-12-09T07:54:42.420854+00:00`
- Dataset: `evals/datasets/retrieval_phase2.jsonl` (SHA-256 `0f5896e487f03ced2433a2b2040cbfac22c2407f0412f99b371a7d3d69bb1441`)
- Collection: `neprag_chunks_nepali_v1` — 950 points, 768 dimensions
- Embedding: `premmm/nepali-embedder-v1` on `cpu` (requested `auto`)
- Legacy collection: `{'collection': 'neprag_chunks', 'points': 153, 'dimension': 1024}`
- Evidence audit: 55/55 pages found; 12 exact quoted snippets found in their indexed chunks.

The original v2/v3 datasets and prior result artifacts were not overwritten. This runner used a copy of Qdrant local storage and performed no writes.

## Metrics by split

Recall is question-level: any labeled passage at or before rank *k*. Precision counts returned passages matching the labeled source/page, enforcing chunk index when present. nDCG grades exact snippet match as 2 and a source/page match with OCR text divergence as 1. Those page-level matches are coarse and may mark multiple chunks from one page relevant.

### Development

| Retriever | n | R@1 | R@3 | R@5 | R@10 | R@20 | R@50 | MRR@20 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 40 | 27.5% | 32.5% | 35.0% | 47.5% | 57.5% | 77.5% | 0.334 | 0.262 |
| `bm25` | 40 | 40.0% | 47.5% | 52.5% | 55.0% | 65.0% | 70.0% | 0.456 | 0.354 |
| `production_dense_top10_scorecut_025` | 40 | 27.5% | 32.5% | 35.0% | 47.5% | 47.5% | 47.5% | 0.321 | 0.262 |
| `lexical_rerank_dense_top10_scorecut_025` | 40 | 35.0% | 47.5% | 47.5% | 47.5% | 47.5% | 47.5% | 0.404 | 0.322 |
| `rrf_k60` | 40 | 35.0% | 40.0% | 55.0% | 62.5% | 75.0% | 80.0% | 0.430 | 0.374 |
| `rrf_k20` | 40 | 35.0% | 45.0% | 55.0% | 67.5% | 75.0% | 80.0% | 0.441 | 0.376 |
| `rrf_dense_weight_0_7` | 40 | 35.0% | 40.0% | 45.0% | 57.5% | 70.0% | 77.5% | 0.414 | 0.359 |
| `dbsf` | 40 | 35.0% | 50.0% | 57.5% | 70.0% | 75.0% | 80.0% | 0.454 | 0.394 |
| `mmr_dense_lambda_0_7` | 40 | 27.5% | 30.0% | 37.5% | 47.5% | 55.0% | 55.0% | 0.319 | 0.262 |
| `dense_top10_plus_adjacent_chunks` | 40 | 27.5% | 32.5% | 35.0% | 47.5% | 50.0% | 52.5% | 0.323 | 0.262 |

Unanswerable: n=15; mean top cosine `0.348`; top score ≥ cutoff 0.25: 11/15.

### Heldout

| Retriever | n | R@1 | R@3 | R@5 | R@10 | R@20 | R@50 | MRR@20 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 13 | 15.4% | 38.5% | 53.8% | 61.5% | 69.2% | 76.9% | 0.328 | 0.358 |
| `bm25` | 13 | 30.8% | 38.5% | 38.5% | 38.5% | 38.5% | 53.8% | 0.352 | 0.286 |
| `production_dense_top10_scorecut_025` | 13 | 15.4% | 38.5% | 53.8% | 61.5% | 61.5% | 61.5% | 0.321 | 0.358 |
| `lexical_rerank_dense_top10_scorecut_025` | 13 | 30.8% | 46.2% | 53.8% | 61.5% | 61.5% | 61.5% | 0.413 | 0.413 |
| `rrf_k60` | 13 | 30.8% | 53.8% | 53.8% | 61.5% | 61.5% | 76.9% | 0.425 | 0.433 |
| `rrf_k20` | 13 | 30.8% | 53.8% | 53.8% | 61.5% | 61.5% | 76.9% | 0.426 | 0.434 |
| `rrf_dense_weight_0_7` | 13 | 30.8% | 53.8% | 61.5% | 61.5% | 69.2% | 76.9% | 0.434 | 0.438 |
| `dbsf` | 13 | 38.5% | 53.8% | 53.8% | 61.5% | 61.5% | 76.9% | 0.476 | 0.457 |
| `mmr_dense_lambda_0_7` | 13 | 15.4% | 38.5% | 46.2% | 61.5% | 61.5% | 61.5% | 0.309 | 0.352 |
| `dense_top10_plus_adjacent_chunks` | 13 | 15.4% | 38.5% | 53.8% | 61.5% | 61.5% | 61.5% | 0.321 | 0.358 |

Unanswerable: n=5; mean top cosine `0.358`; top score ≥ cutoff 0.25: 4/5.

## Adjacent-chunk recovery

- development: dense top-10 found evidence for 19/40; after adding adjacent chunks 21/40; rescued 2; mean 17.0 chunks added.
- heldout: dense top-10 found evidence for 8/13; after adding adjacent chunks 8/13; rescued 0; mean 16.2 chunks added.

Manual review of the 20 unanswerable questions found no top dense passage that answered the asked fact. However, 15 top scores were at or above the production 0.25 cutoff, so the current cutoff admits unrelated context for those negative questions. The per-question top passages are in the JSON artifact.

## Per-book and per-category results

R@5 for dense, BM25, current production dense+lexical rerank, and DBSF. Very small category counts are descriptive only.

| Group | n | Dense | BM25 | Prod. lexical rerank | DBSF |
|---|---:|---:|---:|---:|---:|
| Source: `LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf` | 15 | 20.0% | 33.3% | 26.7% | 33.3% |
| Source: `champa_print.pdf` | 23 | 47.8% | 60.9% | 65.2% | 73.9% |
| Source: `munamadan.pdf` | 15 | 46.7% | 46.7% | 46.7% | 53.3% |
| Category: `authorship` | 3 | 33.3% | 33.3% | 33.3% | 33.3% |
| Category: `cause-and-effect` | 1 | 0.0% | 0.0% | 0.0% | 0.0% |
| Category: `character` | 11 | 36.4% | 45.5% | 54.5% | 54.5% |
| Category: `character-location` | 2 | 100.0% | 100.0% | 100.0% | 100.0% |
| Category: `conceptual` | 4 | 50.0% | 25.0% | 50.0% | 75.0% |
| Category: `direct-factual` | 12 | 33.3% | 83.3% | 58.3% | 83.3% |
| Category: `event` | 5 | 60.0% | 40.0% | 80.0% | 60.0% |
| Category: `multi-passage` | 2 | 50.0% | 50.0% | 0.0% | 50.0% |
| Category: `nepali-word-form` | 1 | 100.0% | 0.0% | 100.0% | 0.0% |
| Category: `numerical-detail` | 2 | 0.0% | 0.0% | 0.0% | 0.0% |
| Category: `plot-event` | 3 | 66.7% | 66.7% | 66.7% | 100.0% |
| Category: `poetry-detail` | 5 | 20.0% | 40.0% | 20.0% | 20.0% |
| Category: `sequence` | 2 | 0.0% | 0.0% | 0.0% | 0.0% |

## Latency and error analysis

| Stage | Mean (s) | Median (s) | p95 (s) |
|---|---:|---:|---:|
| query_embedding | 0.0377 | 0.0291 | 0.0991 |
| qdrant_dense | 0.0361 | 0.0277 | 0.0760 |
| dense_total | 0.0745 | 0.0575 | 0.1637 |
| bm25 | 0.0021 | 0.0019 | 0.0040 |

Embedding model initialization: `2.809s`.
Failure classifications: `{'candidate_generation_miss': 7, 'fusion_ranked_below_best_individual': 8, 'lexical_miss_dense_rescue': 11, 'dense_miss_lexical_rescue': 5}`.

Full rankings, per-result scores, point IDs, page metadata, and passage text are stored once-per-question candidate in the JSON artifact. It also contains the unanswerable query top results for manual relevance review.

## Findings and limits

- There are 53 answerable labels across the three active books, including 15 for Munamadan; question coverage is still uneven.
- Most source-visual evidence snippets are not exact substrings of current OCR chunks. Results therefore use source/page relevance (and chunk index where supplied); exact-snippet alignment is separately reported by preflight.
- This is a convenience sample, not a representative benchmark. Fusion or MMR results are experimental and must not be promoted without a larger reviewed set.
- This runner changes no production retrieval settings and performs no Qdrant writes.
- Relationship and cross-chapter interpretation questions remain unrepresented; multi-passage and sequence have only a few examples. Do not tune those categories based on this sample.
- Learned reranking was not tested: no Nepali-validated reranker was available in this local run. MMR was tested as a ranking-only baseline; adjacent chunks were appended as context candidates, not used to reorder relevant seeds.
- Query rewriting is pending until the user's selected local model is available. No query expansion was included in these scores. The earlier local Qwen checks were not corpus retrieval experiments and contribute no reported metrics; no Qwen calls were made after the user's correction.
- No production retrieval configuration was changed. The small, mixed held-out results do not justify enabling BM25 fusion, DBSF, MMR, or query expansion by default.
- Answer generation, context builder sufficiency, citation validation, and end-to-end faithfulness were not tested in this retrieval-only evaluation.
