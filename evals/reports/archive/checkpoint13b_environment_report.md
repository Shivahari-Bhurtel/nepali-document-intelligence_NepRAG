# Checkpoint 13B — Environment Recovery Report

## Scope and preservation

Active checkout: `/home/shiva/Downloads/NepRAG 3/NepRAG 2`. The Desktop checkout was not accessed. Existing uncommitted changes were preserved. No model was downloaded, no PDF or OCR correction was changed, and no Qdrant collection or point was written, deleted, migrated, or re-indexed.

The frozen benchmark was verified before activity: `evals/datasets/archive/retrieval_quality_v3.jsonl` has SHA-256 `df46f045592c834a5486cec9ceefcae6fb02eb7f6294c7c6503a813366b9d7ff` (112 questions: 80 answerable, 20 unanswerable, 12 ambiguous). The v2 dataset hash remains `4201490f947d081ed28b2a01c74fd9ecf46d5aca28509cdf0c2662809a5ffc61`; pilot hash remains `bb91f9a8f390a55e12f93bdc61603c371b89a4d3fde282180c27bc3503100e5a`.

## Initial environment observation and recovery

The first sandbox-scoped inspection could not see NVIDIA device nodes or localhost services. A host-level, read-only inspection showed this was a visibility boundary: NVIDIA driver `620.85.02` was loaded, `/dev/nvidia*` existed on the host, and `nvidia-smi` reported an RTX 3050 Laptop GPU (6 GiB) with about 3.7 GiB free. No driver reinstall, package change, reboot, or other system modification was needed.

The project venv reports PyTorch `2.15.0+cu132`, CUDA build `13.2`, and `torch.cuda.is_available() == True` on the host. `premmm/nepali-embedder-v1` was fully cached (about 951 MB of weights) and loaded with Hugging Face offline mode enabled. A real Nepali query embedding was finite, 768-dimensional, and had norm 1.0. No model download occurred.

At the time of service recovery, host memory was 15 GiB total, roughly 2.9 GiB available, and 4 GiB swap was nearly exhausted. Project disk had about 366 GiB free. The expected 4.92 GB NepaliGPT-2.0 Q4_K_M GGUF was readable. An existing llama.cpp server (PID 7601) was already listening on `127.0.0.1:9931`; it was not duplicated or restarted. `/health` returned HTTP 200 and `/v1/models` identified that GGUF with a 1,024-token context. Before FastAPI startup, a small direct Nepali completion succeeded (`नेपालको राजधानी काठमाडौं हो।`): 17 generated tokens, about 12.24 tokens/second, and about 16.69 seconds prompt processing. This standalone check did not exercise RAG.

FastAPI was not running, so it was started once on `127.0.0.1:8000` using the project's `.env` and `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`. Its embedding model initialized from cache. `/health` returned `status=ok` and `generation_status=available`; `/documents` listed all four indexed PDFs. The health field `ollama_status` is an existing response label; no Ollama process or dependency was introduced.

Read-only inspection of embedded Qdrant metadata and SQLite storage confirmed the active `neprag_chunks_nepali_v1` collection is cosine / 768 dimensions with 1,107 points; legacy `neprag_chunks` is cosine / 1,024 dimensions with 153 points. The four documents listed by the API were Champa (151 chunks), Shakuntala (701), Ananda Sataka (24), and Prithviraj Chauhan (231).

## Smoke test and stopping point

The selected frozen question was `champa-author`: “चम्पा उपन्यासका लेखक को हुन्?” The actual FastAPI `/chat` request returned HTTP 504 after 120.349 seconds with `Answer generation timed out.` The API performance log identified `GenerationTimeoutError`; it did not return retrieval/context traces, so retrieval completion and citation validation cannot be claimed. The earlier standalone generation success does not establish that the RAG pipeline completed.

For diagnosis only, a single bounded direct OpenAI-compatible llama.cpp request (8 output tokens, 35-second client timeout) after the `/chat` timeout also timed out. Meanwhile `/health` and `/v1/models` continued to return HTTP 200. This confirms generation stalled during the RAG attempt despite earlier standalone success and healthy status/model endpoints. During the incident, RAM reported about 2.4 GiB available and swap was fully consumed; GPU memory usage was about 3.2 GiB. Resource contention after loading the embedder is a plausible contributor, but the exact llama.cpp stall cause is unconfirmed. No further generation request was sent.

Per the checkpoint's smoke-test gate, the 112-question benchmark was not started. The separate Checkpoint 13B results file records all 112 as blocked after the failed smoke, with no fabricated retrieval, context, answer, citation, latency, or quality values.
