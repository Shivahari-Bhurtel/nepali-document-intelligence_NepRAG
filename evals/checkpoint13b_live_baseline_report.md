# Checkpoint 13B — Live Baseline Report

## Status: blocked at the mandatory smoke test

The frozen v3 benchmark was verified (112 questions; SHA-256 `df46f045592c834a5486cec9ceefcae6fb02eb7f6294c7c6503a813366b9d7ff`). Services and the embedding environment recovered, but the one-question FastAPI smoke did not complete generation. The full benchmark was therefore not run, as required by the smoke-test gate.

## Environment and preflight

| Check | Result |
|---|---|
| Checkout | `/home/shiva/Downloads/NepRAG 3/NepRAG 2`; Desktop checkout untouched |
| GPU / CUDA | RTX 3050 Laptop 6 GiB; driver 620.85.02; project PyTorch 2.15.0+cu132; CUDA available |
| Embedding model | Cached `premmm/nepali-embedder-v1`; offline load succeeded; query vector 768D, finite, norm 1.0 |
| llama.cpp | Existing process reused at `127.0.0.1:9931`; health and model endpoints HTTP 200; NepaliGPT-2.0 Q4_K_M, n_ctx 1024 |
| FastAPI | Started once at `127.0.0.1:8000`; `/health` HTTP 200; `/documents` lists all four indexed PDFs |
| Qdrant | Read-only verified active collection: 1,107 points / 768D; legacy: 153 / 1,024D |
| Resources | 15 GiB RAM; about 2.9 GiB initially available; 4 GiB swap nearly exhausted; about 366 GiB disk free |
| Model downloads / corpus writes | None |

The four API-listed sources are `champa_print.pdf` (151 chunks), `LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf` (701), `sahityaras-aananda-sataka.pdf` (24), and `sahityaras-prithviraj-chauhan.pdf` (231).

## Smoke-test record

- Before FastAPI startup, a standalone llama.cpp Nepali completion succeeded: `नेपालको राजधानी काठमाडौं हो।` (17 tokens, about 12.24 tokens/second, about 16.69 seconds prompt processing). This tested the model in isolation, not the RAG pipeline.
- Benchmark item: `champa-author` — “चम्पा उपन्यासका लेखक को हुन्?”; expected answer: लक्ष्मीप्रसाद देवकोटा; source evidence: Champa, physical page 1.
- Actual API: `POST http://127.0.0.1:8000/chat`; HTTP 504 after 120.349 seconds; response: `Answer generation timed out.`
- The API performance event classified the failure as `GenerationTimeoutError`. No answer or citations were returned. The API did not expose a retrieval/context trace for the failed call, so retrieval, context construction, and citation validation are unverified.
- Diagnostic after the API failure: one direct llama.cpp chat completion limited to 8 output tokens and 35 seconds also timed out. `/health` and `/v1/models` remained HTTP 200. During the incident, swap was fully consumed and GPU memory use was about 3.2 GiB. Resource contention after embedder initialization may contribute, but the exact server-side cause is unknown. The initial standalone generation success does not establish end-to-end functionality.
- No retry of `/chat` was made. The benchmark was not started.

## Coverage and metrics

| Group | Evaluated | Blocked | Metrics |
|---|---:|---:|---|
| Answerable (80) | 0 | 80 | Correct answer, evidence support, incorrect answer, incorrect abstention, and citation accuracy: not measured |
| Unanswerable (20) | 0 | 20 | Correct abstention and unsupported answer: not measured |
| Ambiguous (12) | 0 | 12 | Correct clarification, direct-answer, and abstention rates: not measured |
| Total (112) | 0 | 112 | Mean/median benchmark latency, retrieval recall/MRR, success/error rates: not measured |

Each blocked record in `checkpoint13b_live_baseline_results.json` retains its ground truth and states that no benchmark request was sent. The smoke request is reported separately and is not counted as a benchmark result.

## Failure diagnosis and comparison

Confirmed: an initial standalone completion succeeded, but the application request timed out at the configured 120-second limit and a later bounded direct inference request also failed to complete. The host health endpoint alone does not establish model-generation readiness. The exact underlying cause (server inference stall, resource contention, or another runtime issue) is unknown. There is no evidence to assign a retrieval, context, answer-quality, citation, or abstention failure.

Historical Checkpoint 7 / v2 retrieval values (R@1 .542, R@3/5/10 .625, MRR@10 .569) are historical retrieval-only measurements and are not comparable to a generation baseline. No fresh v3 answer or retrieval metrics were produced.

## Preservation and next step

The v3, v2, and pilot hashes were checked; all remain unchanged. Existing Qdrant point counts and dimensions were inspected read-only. No production setting, prompt, dataset, source PDF, OCR manifest, collection, or vector was altered. The only active services started were the previously absent FastAPI process; the existing llama.cpp process was reused.

The next step is to inspect llama.cpp runtime logs and system memory pressure, restore inference completion, then rerun only the required smoke question. Begin the sequential 112-question benchmark only after `/chat` returns a valid grounded response with citations.
