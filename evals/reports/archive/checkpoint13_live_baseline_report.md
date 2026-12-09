# Checkpoint 13 — Fresh Live Baseline Report

## Status: blocked before first request

The v3 benchmark is frozen at 112 items (SHA-256 `df46f045592c834a5486cec9ceefcae6fb02eb7f6294c7c6503a813366b9d7ff`). No `/chat` or direct generation requests were sent. This is a preflight-blocked baseline, not an evaluation with zero accuracy.

`evals/results/archive/checkpoint13_live_baseline_results.json` contains one explicit `not_evaluated_environment_blocked` record for each of the 112 questions. Retrieval, reranking, context, answer, citation, abstention, latency and error fields are null because no request ran. Evaluated count is 0/112; skipped/blocked count is 112/112.

## Preflight

| Check | Result |
|---|---|
| Active checkout | `/home/shiva/Downloads/NepRAG 3/NepRAG 2` |
| llama.cpp endpoint | `http://127.0.0.1:9931/health` refused connection |
| FastAPI endpoint | `http://127.0.0.1:8000/health` refused connection |
| Duplicate inference/API process | None found (`llama-server`, `uvicorn`, Qdrant service absent from process listing) |
| llama.cpp executable | `/usr/bin/llama-server`, version `1.1.1-dev` |
| Model file | Present, 4,920,735,200 bytes at `/home/shiva/AI-Models/NepRAG/nepaligpt-2.0-q4_k_m.gguf` |
| GPU driver | `nvidia-smi` failed to communicate with NVIDIA driver |
| Project Torch CUDA | `torch.cuda.is_available() == False` (`torch 2.15.0+cu132`) |
| Memory at preflight | 15 GiB total, ~3.5 GiB available; 4 GiB swap essentially full (~41 MiB free) |
| Disk | ~366 GiB available on project/model filesystem |
| Active Qdrant collection metadata | Local Qdrant metadata has `neprag_chunks_nepali_v1`, cosine, 768 dimensions |
| Active / legacy point counts | Read-only SQLite inspection: 1,107 and 153 respectively; no Qdrant API writes or collection open occurred |
| Original PDFs | All four are present; PyMuPDF reports 56, 378, 24, and 231 pages respectively |
| OCR manifest | Not modified |

The local Qdrant point counts were read via SQLite `mode=ro` only. The active collection is historically reported as the Nepali collection; read-only storage count confirms 1,107 point rows. No vector payloads were changed or re-indexed.

## Recovery decision

The 4.92 GB model file is larger than available RAM before accounting for runtime, context/KV cache, or the already running desktop workload. CUDA cannot be used. Starting CPU inference risks exhausting memory and swap; I did not attempt it. I did not start duplicate llama.cpp or FastAPI processes, install packages, change production settings, or request privileged system changes. Restoring NVIDIA driver access may require host-level driver recovery/reboot; that operation was not attempted.

## Metrics and failure diagnosis

No fresh answer-generation or end-to-end metrics exist. Answer accuracy, evidence-support rate, citation accuracy, abstention rates, unsupported answer rate and latency are **not measured**. No per-question failure-stage classification can be assigned without retrieval/context/model traces.

Prior historical retrieval metrics remain separate: R@1 .542, R@3/5/10 .625, MRR@10 .569 on 24 answerable v2 questions. Prior report-only generation claims and the earlier Phase 5 timeout were not recast as fresh v3 results.

## Production configuration left untouched

The source configuration remains: `premmm/nepali-embedder-v1`; collection `neprag_chunks_nepali_v1`; top-K 10; minimum score .25; lexical rerank weight .20; code default context cap 800 characters; NepaliGPT-2.0 Q4_K_M; temperature .1; timeout 120s; 64 output tokens. No prompt, retrieval, context, citation or abstention rule was edited.
