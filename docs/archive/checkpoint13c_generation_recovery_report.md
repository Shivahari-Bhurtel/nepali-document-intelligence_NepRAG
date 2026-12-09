# Checkpoint 13C — Local Generation Recovery

## Result

**Generation runtime restored and repeatedly exercised; answer-quality verification remains partial.** The frozen benchmark was not run. The live `/chat` path now completes reliably in the sampled requests, but several answerable questions still produced safe abstentions because their selected context did not support the expected answer. Retrieval and citation/support behavior were left unchanged as requested.

## Confirmed failure causes

1. **The RAG prompt did not fit the old context together with its configured answer budget.** Using the production retrieval, reranking, context builder, and prompt builder for `champa-author`, llama.cpp's `/apply-template` and `/tokenize` endpoints measured a 1,012-token prompt. The old server exposed a 1,024-token context while NepRAG requested up to 64 answer tokens: 1,012 + 64 exceeds 1,024. This was a confirmed context-budget mismatch and could truncate or overflow RAG calls. The observed 120-second timeout itself did not expose a llama.cpp error, so this mismatch is not claimed as the sole cause of the stall.

2. **The old server allocated four inference slots for a serialized application.** `/props` reported four slots at 1,024 tokens each. NepRAG's API `operation_lock` holds the complete retrieval/generation operation serially, so the other slots were unused and consumed context/KV and working memory.

3. **Co-resident memory pressure correlated with the direct inference stall.** With llama.cpp and the API's loaded CUDA embedder running, RAM had about 1.65 GiB available, swap had about 25 MiB free, and VRAM had about 2.6 GiB free. After gracefully stopping the API, this recovered to about 3.1 GiB available RAM and 3.5 GiB free VRAM; the same llama.cpp process then completed a direct request in 13.1 seconds. This controlled observation supports resource contention, but no CUDA OOM message or lower-level deadlock trace was available to prove the precise mechanism.

The previous FastAPI event classified the failure as `GenerationTimeoutError`. The API did not expose retrieval/context details for that failed request. In the recovered live call, the pipeline log shows query embedding (0.813 s), Qdrant retrieval (0.020 s), context construction (0.001 s), zero meaningful lock wait, and successful model invocation (33.056 s). That traces the recovered request through retrieval and generation and rules out a FastAPI lock queue as its delay source.

## Files changed

- `scripts/start_llama_server.sh` — new local launcher with safe, explicit single-slot defaults and duplicate-port protection.
- `README.md` — local startup command now uses the launcher and documents the runtime choices.
- `docs/archive/checkpoint13c_generation_recovery_results.json` — raw direct and `/chat` checks, responses, citations, timing and resource snapshots.
- `docs/archive/checkpoint13c_generation_recovery_report.md` — this report.
- `evals/reports/archive/checkpoint13_final_report.md` — appended the Checkpoint 13C outcome.

No Python generation, API, retrieval, embedding, or citation code was changed.

## Runtime settings

| Setting | Previous server | Recovered server | Reason |
|---|---:|---:|---|
| Context | 1,024 | 2,048 | Measured RAG prompt was 1,012 tokens before the requested answer budget. |
| Parallel slots | Auto: 4 observed | 1 | NepRAG serializes calls; unused concurrent contexts add memory cost. |
| GPU layers | 12 | 12 | Kept the working, user-provided offload level. |
| Batch | 128 | 64 | Reduce temporary inference workspace. |
| Micro-batch | 64 | 16 | Reduce temporary GPU workspace while retaining the existing model. |
| Threads | 6 | 6 | Kept the existing setting. |
| NepRAG output/context settings | 64 tokens / 800 chars | unchanged | No production generation or RAG setting was changed. |

The launcher was verified to report `n_ctx=2048` and one slot. A second launch attempt while port 9931 was occupied exited with status 1 and the duplicate-server warning.

## Direct llama.cpp tests

Five sequential OpenAI-compatible completion requests all returned HTTP 200 with nonempty parseable text. Latencies were **1.728, 1.401, 1.634, 1.368, and 1.295 seconds** (mean 1.485 s; range 1.295–1.728 s) at about 13 tokens/second. The requests were capped at 12 tokens, so several snippets end mid-sentence; this was a bounded repeatability test, not a language-quality test. RAM availability changed from 7,734 to 7,689 MiB, swap free stayed at 1,995 MiB, and GPU memory stayed at 2,265 MiB used / 3,561 MiB free.

## FastAPI `/chat` tests

Fourteen sequential calls (the required `champa-author` smoke plus 13 additional distinct answerable questions) returned HTTP 200. There were no request timeouts or server crashes. Latencies ranged from 4.178 to 33.924 seconds (mean 20.274 s; median 21.773 s). The smoke call used 1,012 prompt tokens and returned in 33.924 seconds, with prompt evaluation 30.536 s and generation 2.503 s.

The following three additional answers matched their expected answer and evidence page/chunk and passed the existing citation/support validation:

| Question | Response | Returned citation | Assessment |
|---|---|---|---|
| `ananda-opening-image` | “संसारले दुःख नाना लपेट्छ । [1]” | Ananda Sataka, physical page 1, chunk 0 | Supported and correct. |
| `champa-mirror-song` | “चम्पाले फिल्मका गाना ऐनाअगाडि गुनगुनाउँथिन् । [1]” | Champa, physical page 30, chunk 76 | Supported and correct. |
| `shakuntala-dream-setting` | “शकुन्तला सपनामा वनमा परीसँग थिइन् । [1]” | Shakuntala, physical page 89, chunk 158 | Supported and correct. |

The `champa-author` smoke returned “चम्पा उपन्यासका लेखक देवकोटा हुन् । [1]” citing Champa page 4, chunk 4. The page-4 context contains a reference to “देवकोटाज्युको परम्परा,” so the surname has a source anchor, but the full expected name and the visually verified page-1 passage were not retrieved. This is a partial answer and a retrieval/context limitation, not a fully verified author answer.

Ten other answerable test questions returned the application's insufficient-context abstention with no citation. This preserves the existing support safeguards. Some returned source references were on expected pages, so the remaining failures may include answer phrasing/lexical-support false negatives as well as retrieval misses; the original candidate text is not exposed after safe abstention, so those subcauses cannot be separated here. No support rule was weakened.

All four citation-bearing responses had citation IDs validated against context references. Three matched their question's expected source, physical page, and chunk. The partial `champa-author` citation pointed to a real Champa page but not the expected page/chunk.

## Resource and integrity checks

With the embedder and recovered llama.cpp server co-resident after chat tests: about 6,630 MiB RAM available, 1,068 MiB swap free, and GPU use 3,334 MiB / 2,492 MiB free. No OOM occurred; memory did not exhaust during the repeated requests. The API and llama.cpp health endpoints returned HTTP 200, and `/documents` listed all four indexed PDFs.

Read-only Qdrant verification remained 1,107 points / 768 dimensions in `neprag_chunks_nepali_v1` and 153 points / 1,024 dimensions in legacy `neprag_chunks`. The v3, v2, and pilot dataset hashes remained unchanged. No PDF, OCR correction, cache, vector, or collection was modified.

## Tests

- `bash -n scripts/start_llama_server.sh` — passed.
- Duplicate-port guard check — passed; launcher correctly refused a second server.
- Five direct generation requests — passed.
- Fourteen sequential live `/chat` requests — all returned HTTP 200; 3 fully supported expected answers plus the partial author smoke, 10 safe abstentions.
- `python -m unittest tests.test_generation -v` — 27 tests, 26 passed, 1 optional live test skipped.
- Combined `tests.test_generation tests.test_api` run — generation tests passed, but the first API `TestClient` case hung during portal startup in this Python 3.14 environment and was interrupted. Live HTTP `/chat` tests above exercised the real API instead.
- `git diff --check` — passed.
- Frozen benchmark SHA-256 — unchanged: `df46f045592c834a5486cec9ceefcae6fb02eb7f6294c7c6503a813366b9d7ff`.

## Remaining limitations

Generation now completes repeatedly with the local model while the application embedder is loaded. The API answer-quality sample is not uniformly correct: safe abstentions and the partial author citation expose separate retrieval/context/support behavior that this runtime repair did not change. The full 112-question benchmark remains unrun, and the Python 3.14 `TestClient` startup hang remains an environment-level test limitation.
