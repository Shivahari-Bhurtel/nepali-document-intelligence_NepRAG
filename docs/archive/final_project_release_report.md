# NepRAG — Final Project Release Report

**Workspace audited:** `/home/shiva/Downloads/NepRAG 3/NepRAG 2`<br>
**Release checkpoint:** 12<br>
**Scope:** Documentation, reproducibility, dependency and repository-hygiene review. No RAG behavior, models, Qdrant data, PDFs, or evaluation records were changed.

## Project architecture

NepRAG accepts PDFs through FastAPI, stores managed uploads locally, extracts page text with PyMuPDF, and uses Tesseract with Nepali and English language data for scanned or suspicious pages. Each physical page is NFC-normalized and whitespace-cleaned, then split with the loaded Nepali embedding tokenizer into page-isolated chunks. A SQLite cache reuses versioned extraction and chunk results for unchanged PDFs.

LangChain's Hugging Face integration generates normalized 768-dimensional vectors using `premmm/nepali-embedder-v1`, with a 256-token input limit and automatic CUDA selection/CPU fallback. Embedded Qdrant persists the active Nepali collection at `data/qdrant/`; the versioned default is `neprag_chunks_nepali_v1`. The incompatible 1,024-dimensional legacy BGE-M3 collection `neprag_chunks` is kept separate and is not opened by the application.

For a question, NepRAG applies the same Unicode/whitespace preprocessing, embeds it with the same model, retrieves from the active collection, applies the configured similarity cutoff, and reranks with lexical overlap. Four audited OCR corrections are applied as a hash- and physical-page-scoped overlay to retrieved context only. A context builder deduplicates and bounds passages and assigns citation IDs. A reusable LangChain-compatible client sends the question and context to NepaliGPT-2.0 Q4_K_M through llama.cpp's local OpenAI-compatible API. Citation IDs and a lightweight evidence-support rule are checked before the response is returned; these checks do not guarantee factual correctness. React/TypeScript displays the answer, source citations, document library, upload controls, and PDF viewer.

## Technology and models

- Python, LangChain Core, LangChain Hugging Face, LangChain Qdrant, Sentence Transformers, Transformers
- FastAPI, Uvicorn, Pydantic, embedded local Qdrant, SQLite
- PyMuPDF, Tesseract OCR (`nep` and `eng`)
- React, TypeScript, Vite, PDF.js
- Embeddings: `premmm/nepali-embedder-v1`, 768 dimensions, normalized, 256-token maximum
- Generation: `universalml/NepaliGPT-2.0`, loaded from a separately supplied Q4_K_M GGUF by llama.cpp

Model weights are not included in the repository. Generation uses a local HTTP endpoint and does not require a paid inference API or external API key. The embedding model may need to be downloaded from Hugging Face on first use.

## Implemented features

- PDF upload, extraction, OCR fallback, extraction-quality metadata and physical page preservation.
- Nepali Unicode preprocessing and tokenizer-aware, page-isolated chunking.
- Persistent, configuration-versioned extraction/chunk caching and deterministic Qdrant point identity.
- Nepali embedding, versioned local Qdrant storage, semantic retrieval and lexical reranking.
- Hash/page-scoped OCR correction overlay for the four reviewed corrections.
- Bounded context construction, citation-ID validation, evidence-support checks and abstention behavior.
- Local NepaliGPT generation through llama.cpp and FastAPI health, ingestion, document, PDF and chat endpoints.
- React frontend for document management, chat, citation presentation and PDF viewing.

Not implemented or not fully verified: server-side upload progress/status jobs, model-grounded multi-turn chat history, citation passage highlighting, comprehensive browser automation, or generally reliable answers to arbitrary Nepali questions.

## Evaluation results

### Live retrieval evaluation

The saved report `evals/reports/archive/checkpoint9b_live_retrieval_report.md` records a fresh read-only run against `neprag_chunks_nepali_v1` (1,107 points, 768 dimensions), using the 30-question v2 dataset (24 answerable, 6 unanswerable), fresh query embeddings, score cutoff `0.25`, and lexical reranking weight `0.20`.

| Metric, answerable set (n=24) | Measured result |
|---|---:|
| Recall@1 | 0.542 |
| Recall@3 | 0.625 |
| Recall@5 | 0.625 |
| Recall@10 | 0.625 |
| MRR@10 | 0.569 |
| Retrieval latency, all 30 questions | median 0.0109 s; mean 0.0110 s |

Relevance was based on expected source filename and physical page, plus chunk index where specified. Recall@k is the share of answerable questions with a relevant labeled passage among the first k results. MRR@10 is the mean reciprocal rank of the first relevant result within ten, with zero for a miss. These are retrieval metrics, not answer-quality or answer-accuracy metrics. The report notes only 23 of 25 evidence snippets matched their labeled chunks and three of six unanswerable questions still retained passages above the score cutoff.

### Live generation and answer quality

The Checkpoint 12 request supplies a later answer-quality summary: 3/10 answerable questions produced fully supported answers, 7/10 answerable questions abstained, 2/2 unanswerable questions were correctly abstained, and returned citations in that run were accurate. The named supporting artifact `evals/checkpoint9b_phase6_quality_report.md` is missing from this checkout. These figures are therefore reported as supplied by the release brief and are not independently verified from per-question records in this audit.

The available `evals/reports/archive/checkpoint9b_live_rag_report.md` is an earlier, separate Phase 5 run: its first request timed out at about 120.28 seconds, no answer or citation was returned, and the remaining questions were not sent. That attempt has no computable answer success or citation accuracy. Checkpoint 11 later verified live API communication, upload/document management, and two sequential chat responses, but the known-content request abstained and returned no answer citation. Its report classifies actual browser citation clicking and page scrolling as not tested. These separate observations are not merged into a single score.

## Setup and runtime verification

The README documents system prerequisites, Python and frontend dependency setup, environment variables, model-file placement, and separate llama.cpp, FastAPI and Vite startup terminals. Runtime configuration was cross-checked against `neprag/embedding.py`, `neprag/generation.py`, `neprag/qdrant_store.py`, `neprag/api.py`, `frontend/src/api.ts`, `.env.example`, and `frontend/.env.example`.

Environment facts observed in this checkout:

- `.venv/bin/python` resolves to system Python 3.14.10. No formal `requires-python` declaration exists.
- The venv interpreter has no `pip` module. This checkpoint did not recreate the environment or install packages. A clean setup needs the OS-provided `python-pip` package before `pip install -r requirements.txt`.
- Backend dependencies are pinned in `requirements.txt`; frontend dependencies and the Node `>=20.19.0` requirement are in `frontend/package.json`, with `frontend/package-lock.json` checked in.
- The active machine has Node 26.14.0, Tesseract 5.5.5, and `eng`, `nep`, and `osd` Tesseract language data. These are observed versions, not all declared project support constraints.
- The Python manifest pins `pymupdf==2.2`, LangChain integrations, Qdrant, FastAPI, Uvicorn, and multipart support. No package versions were changed during this checkpoint.
- `.env`, `.env.*` except examples, model files (`*.gguf`), Qdrant data, ingestion cache, uploaded PDFs, virtual environments, and `node_modules` are ignored. The tracked-file audit found no `.env`, GGUF, Qdrant storage, or uploaded-PDF paths. No credentials were added.

The release remains dependent on a working local Python dependency environment and separately installed model/OCR assets. Python 3.14.10 is the observed runtime; compatibility with all declared dependencies on every platform is not guaranteed by a project Python version range.

## Validation performed

| Check | Result |
|---|---|
| `cd frontend && npm run build` | **PASS** — TypeScript and Vite production build completed. Vite warned that the minified JS bundle is about 710 kB and the PDF worker about 1.27 MB. |
| Python syntax compilation over `neprag/`, `scripts/`, and `tests/` | **PASS** — 32 Python files compiled in memory. |
| `tests.test_generation` | **PASS** — 27 run: 26 passed; one opt-in live llama.cpp test skipped. |
| `tests.test_retrieval tests.test_ocr_corrections` | **PASS** — 16 passed. |
| `tests.test_embedding tests.test_qdrant_store tests.test_ingestion_cache` | **PASS** — 26 passed. |
| `tests.test_chunking.ChunkingUnitTests tests.test_context_builder` | **PASS** — 22 passed. |
| Combined eight-module focused test command | **TIMED OUT** after 75 seconds without output; isolated unit modules above subsequently passed. |
| `tests.test_chunking` all classes, including all-four-PDF integration case | **TIMED OUT** at 35 seconds while processing the real-PDF case; no ingestion or Qdrant operation was performed. Unit-only chunking tests passed separately. |
| `git diff --check` | **PASS**. |
| Documentation/configuration consistency assertions | **PASS** — 8 checks covering model, collection, local generation, reranking, config examples, and absence of a machine-specific model path. |
| Full API `TestClient` test | **Not rerun** — Checkpoint 11 documents that it timed out during AnyIO portal startup before reaching the route. |
| Live model, full-corpus ingestion, Qdrant writes, and browser interaction | **Not run** in this checkpoint. |

No Qdrant collection, corpus, model, PDF, migration backup, or evaluation artifact was modified. No dependency installation, commit, or push was performed.

## Files changed in Checkpoint 12

- `README.md` — replaced outdated/inconsistent setup and feature descriptions with implementation-based project, architecture, usage, evaluation and limitation documentation.
- `.env.example` — replaced a personal absolute GGUF model path with a portable path placeholder.
- `docs/archive/final_project_release_report.md` — this final audit and validation report.

All earlier uncommitted application and evaluation changes were preserved. Historical checkpoint reports were left intact.

## Remaining work

1. Restore a Python environment with pip and verify a clean dependency installation on a declared Python version.
2. Add or recover the missing Phase 6 quality report and per-question records so the later answer-quality summary can be independently audited.
3. Improve generation answer support/abstention balance and expand answer evaluation before making stronger quality claims.
4. Complete browser-level tests for citation click and physical-page scrolling; the Checkpoint 11 API unit-test portal hang also remains unresolved.
5. Expand OCR review beyond sampled pages and add citation passage highlighting if desired.

Checkpoint 12 is complete as a documentation and portfolio-readiness pass. The project is locally structured and documented for reproducible setup, with the environment and answer-quality evidence limitations above disclosed.
