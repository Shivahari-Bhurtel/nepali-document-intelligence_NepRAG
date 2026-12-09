# Checkpoint 13 — Phase 4 Generation Diagnosis and Local Model Review

## Status

The frozen v3 benchmark now exists (112 records; 80 answerable, 20 unanswerable, 12 ambiguous; SHA-256 `df46f045592c834a5486cec9ceefcae6fb02eb7f6294c7c6503a813366b9d7ff`). A fresh live `/chat` baseline remains blocked before the first request. See `evals/reports/archive/checkpoint13_live_baseline_report.md` and the 112 explicit blocked records in `evals/results/archive/checkpoint13_live_baseline_results.json`.

At the preflight, FastAPI at port 8000 and llama.cpp at 9931 refused connections. `/usr/bin/llama-server` and the 4,920,735,200-byte NepaliGPT Q4_K_M file exist. `nvidia-smi` could not communicate with the NVIDIA driver; project Torch reports CUDA unavailable. About 3.5 GiB RAM was available with swap effectively exhausted. CPU startup was not attempted because available memory is less than the model file size alone. No request was sent and no generation result is claimed.

## Production configuration inspected (source configuration, not a fresh run)

| Stage | Configuration |
|---|---|
| Embeddings | `premmm/nepali-embedder-v1`, normalized 768-dimensional vectors; CUDA when available, CPU fallback |
| Qdrant | Local `data/qdrant`; `neprag_chunks_nepali_v1`; metadata records cosine/768. Read-only SQLite count: 1,107 active points; 153 legacy points in `neprag_chunks`. |
| Retrieval | `top_k=10`; cutoff `.25`; lexical overlap weight `.20`; OCR correction overlay; query embedding during each production query |
| Context | Whole passage included or omitted by bounded builder; source/page duplicate suppression; production default 800 characters |
| Generation | LangChain-compatible local llama.cpp OpenAI-compatible API; `universalml/NepaliGPT-2.0` Q4_K_M; `http://127.0.0.1:9931/v1`; temperature `.1`; 120-second timeout; 64 output tokens |
| Prompt / validation | Nepali answer instructions; evidence-only grounding; supplied citations only; citation-to-context and lexical claim support checks; unsupported answers abstain |

A prior diagnostic recorded a 1,080-token request against a 1,024-token llama.cpp context when the 800-character context cap was in use; it failed with HTTP 502. A temporary 650-character runtime cap avoided that request-size failure but did not correct the recorded retrieval/context misses. These are prior observations, not fresh measurements, and no setting was changed here.

## Failure diagnosis from available evidence

The saved fresh retrieval evaluation used 30 v2 questions (24 answerable): Recall@1 `.542`; Recall@3/5/10 `.625`; MRR@10 `.569`. It is retrieval-only. Six unanswerables were assessed separately; three passed the score cutoff and returned irrelevant candidates.

Two prior smoke traces documented upstream failures: Shakuntala author evidence was absent from the top ten (retrieval miss); Champa mirror evidence appeared in saved retrieved candidates but not the selected API context (context-selection miss). The 800-character prompt overflow is a context-token budget issue. The earlier 120-second timeout remains unexplained. The 3/10, 7/10 and 2/2 generation figures remain unverified release-brief claims. With no v3 request traces, this report assigns no new stage labels and makes no model-quality claim.

## Local models

Local inventory found one generation weight file: NepaliGPT-2.0 Q4_K_M. Hugging Face cache has the Nepali embedder only; no alternate generation model weights were found. No model was downloaded or loaded.

| Candidate | Suitability and license | 6 GB feasibility | Local status |
|---|---|---|---|
| `universalml/NepaliGPT-2.0` Q4_K_M | Nepali-focused; current selected model. | The 4.92 GB file was previously reported by the user to run with partial GPU offload. Current driver unavailable; CPU memory is insufficient. | File present; endpoint down; not tested in this phase. Prior 11.68–14.02 tok/s is user-reported, not a fresh measurement. |
| `Qwen/Qwen2.5-3B-Instruct` Q4 GGUF | Model card advertises 29+ languages but does not establish Nepali task quality; model page specifies Qwen research license. | Theoretical Q4 weights smaller than current model, but runtime/KV memory and Nepali quality need measurement. | Not cached; not tested. [Model card](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct), [license](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE). |
| `google/gemma-3-4b-it` Q4 GGUF | Google advertises over 140 languages; this does not prove Nepali QA quality. Terms apply. | Theoretical Q4 candidate; 6 GB VRAM may require offload and constrained context. | Not cached; not tested. [Google overview](https://gemma.ai/models/gemma-3/), [model card](https://huggingface.co/google/gemma-3-4b-it). |

These are feasibility candidates, not claims of better answer quality. No prompt/decoding experiments were run because the service was down. No production setting was changed.

## Fine-tuning recommendation

Fine-tuning is not currently the best solution. The frozen set has 80 source-verified answerable examples but no live answer labels; historical failures include retrieval/context misses and context overflow. First restore inference, evaluate the frozen set, and address demonstrated upstream failures. Reconsider LoRA only after collecting more reviewed answer/evidence examples and a repeatable baseline; 6 GB VRAM constrains training.

## Files / next action

This phase updated the model/environment report and created a blocked baseline report plus an explicit 112-question result artifact. No production configuration, Qdrant vector, PDF, OCR manifest, or model was changed. Next: restore NVIDIA driver access and local API/model services safely, smoke-test them, then run the fixed question list sequentially without tuning production settings.
