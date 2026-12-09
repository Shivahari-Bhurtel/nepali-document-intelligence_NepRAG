# NepRAG Checkpoint 13 — Final Report (Phases 2–4)

## Completion status: incomplete; live baseline blocked

The v3 benchmark is now created and frozen. The live generation baseline did not run because the local inference/API services were unavailable, the NVIDIA driver was inaccessible, and CPU startup was not safe with available memory. Therefore Checkpoint 13 is not marked complete.

## Phase 1 — Baseline audit

The pre-existing `evals/reports/archive/checkpoint13_phase1_baseline_report.md` was preserved. It records the historical 30-question v2 retrieval evaluation, missing Phase 6 evidence, retrieval/context issues, and prior Phase 5 timeout separately from any new run.

## Phase 2 — Historical evidence, validator and pilot

- No raw Phase 6 report or question-level records were recovered. The 3/10 supported, 7/10 answerable abstention, 2/2 unanswerable abstention figures remain unverified release-brief claims.
- The saved Phase 5 run is different: first question returned HTTP 504 after 120.281 seconds; 11 were not run.
- Added read-only v2/v3 validator and seven temporary-fixture tests; all passed.
- Preserved the original pilot (40 records, 29 answerable/11 unanswerable) and existing v2 (30, 24/6). Both pass with warnings documented; neither was modified in this continuation.

## Phase 3 — Frozen benchmark

- Created `evals/datasets/archive/retrieval_quality_v3.jsonl`: 112 unique items; 80 answerable, 20 unanswerable, 12 ambiguous.
- SHA-256: `df46f045592c834a5486cec9ceefcae6fb02eb7f6294c7c6503a813366b9d7ff`.
- All answerable items have source PDF, physical page, evidence, visual-check status and rationale. New chunk IDs are not guessed. Four-source primary distribution: Champa 23, Shakuntala 15, Ananda Sataka 25, Prithviraj Chauhan 17.
- Validator: v3 0 hard errors / 5 reviewed shared-evidence warnings; pilot 0/6; v2 0/42. The original pilot and v2 remain unchanged.
- The answerable total is below the requested approximate 90–100; no unverified questions were added to fill the gap. Full counts, warnings and method are in `evals/reports/archive/checkpoint13_benchmark_completion_report.md`.

## Phase 4 — Diagnosis and local model assessment

- Read-only storage inspection showed 1,107 rows in `neprag_chunks_nepali_v1` and 153 in legacy `neprag_chunks`; collection metadata specifies 768 and 1,024 dimensions respectively. No Qdrant writes or reindexing occurred.
- All four original PDFs exist; page counts are Champa 56, Shakuntala 378, Ananda 24 and Prithviraj 231.
- llama.cpp and FastAPI endpoints refused connections. The expected 4.92 GB NepaliGPT GGUF and llama-server binary are present. `nvidia-smi` failed; project Torch CUDA is false. About 3.5 GiB RAM was available and swap was effectively exhausted. CPU model startup was not attempted.
- `evals/results/archive/checkpoint13_live_baseline_results.json` records all 112 questions as blocked before request. Evaluated count is 0/112. Accuracy, evidence support, citation, abstention, latency and failure-stage metrics are not measured.
- Historical v2 retrieval metrics remain R@1 .542, R@3/5/10 .625, MRR@10 .569 (24 answerable); they are not generation results.
- No alternative generation model was cached, downloaded or tested. Qwen2.5-3B-Instruct and Gemma 3-4B are feasibility candidates only. Fine-tuning is not recommended before a real baseline; prior documented issues are upstream in retrieval/context/token budget.

## Preservation and checks

The active Downloads checkout was used. The Desktop checkout was not touched. No reset, stash, branch change, commit, push, PDF/manifest edit, Qdrant write/delete, reindex, model download, or production configuration change was made. All earlier uncommitted changes were preserved.

Focused validator tests pass. v2, pilot and v3 validate with zero hard errors. `git diff --check` was run after artifact creation. A live baseline remains outstanding and must be run after safe driver/service recovery.

## Files created or updated for this continuation

- `evals/datasets/archive/retrieval_quality_v3.jsonl`
- `evals/reports/archive/checkpoint13_benchmark_completion_report.md`
- `evals/reports/archive/checkpoint13_live_baseline_report.md`
- `evals/results/archive/checkpoint13_live_baseline_results.json`
- Updated `evals/reports/archive/checkpoint13_phase3_dataset_report.md`
- Updated `evals/reports/archive/checkpoint13_phase4_generation_report.md`
- Updated `evals/results/archive/checkpoint13_phase4_generation_results.json`
- Updated `evals/reports/archive/checkpoint13_final_report.md`

The Phase 1 report, Phase 2 report, v2 dataset and pilot were preserved.

## Checkpoint 13C — generation runtime recovery; answer quality remains partial

Checkpoint 13C measured a 1,012-token rendered RAG prompt against the old 1,024-token server context while the application could request 64 output tokens. It also found the server had four auto-created slots although the API serializes operations, with low RAM/swap/VRAM headroom when the API embedder was loaded. The local launcher now starts NepaliGPT with one slot, a 2,048-token context, batch 64, micro-batch 16, and unchanged 12-layer GPU offload / six threads. Five direct generation requests passed; fourteen sequential real FastAPI `/chat` calls returned HTTP 200 without timeouts. The standalone and RAG latency/resource results are in `docs/archive/checkpoint13c_generation_recovery_results.json`.

The live answer-quality sample is not fully successful: three of 13 additional answerable questions returned expected, cited answers; ten abstained. The `champa-author` smoke returned a partial surname answer citing a real but non-ground-truth page 4 instead of expected page 1. The evidence support and citation safeguards were preserved. Thus the generation runtime is restored, but answer/retrieval quality needs a separate review. The frozen 112-question benchmark was not run. See `docs/archive/checkpoint13c_generation_recovery_report.md` for details and test results.

## Checkpoint 13B continuation — environment recovered, live baseline still blocked

On 2026-12-08, the active Downloads checkout's host GPU access was confirmed healthy: RTX 3050, NVIDIA driver 620.85.02, and project PyTorch CUDA available. The cached `premmm/nepali-embedder-v1` loaded offline and produced a finite, normalized 768-dimensional query vector. The already-running NepaliGPT llama.cpp server was reused, and FastAPI was started once. Health and document-list endpoints succeeded; all four PDFs were listed. Read-only Qdrant verification still showed 1,107 active 768D points and 153 legacy 1,024D points. A standalone Nepali completion succeeded before FastAPI started (17 tokens at approximately 12.24 tokens/second), but it did not test the RAG pipeline.

The required `champa-author` `/chat` smoke returned HTTP 504 after 120.349 seconds with a generation timeout. A bounded, direct llama.cpp completion diagnostic after that (8 tokens, 35 seconds) also timed out, although health/model endpoints remained responsive. Swap was exhausted during the incident. This establishes a generation stall during the RAG attempt despite the earlier standalone success; its exact underlying cause remains unknown. Retrieval/context details were not returned, and no answer, citation, accuracy, abstention, latency-distribution, or retrieval metric is claimed. In accordance with the smoke gate, 0/112 benchmark questions were sent; all 112 are explicitly marked blocked after the smoke failure in `evals/results/archive/checkpoint13b_live_baseline_results.json`.

See `evals/reports/archive/checkpoint13b_environment_report.md` and `evals/reports/archive/checkpoint13b_live_baseline_report.md` for the environment observations, failed smoke, limits, and preservation checks. The original v3 benchmark, v2 dataset, and pilot hashes remain unchanged. Checkpoint 13 remains incomplete until generation responds successfully and the live baseline can be run.

## Recommended next step

Restore NVIDIA driver access and confirm sufficient free memory. Start only the existing llama.cpp and FastAPI services if not already running; verify health and model identity, then run the frozen 112 questions sequentially. Preserve every result and failure. Do not tune or modify production behavior until that baseline is reviewed.
