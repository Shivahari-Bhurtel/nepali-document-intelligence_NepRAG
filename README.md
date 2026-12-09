# NepRAG

NepRAG is a locally run Nepali book question-answering application for Munamadan, Champa, and Shakuntala. It retrieves passages from those three fixed books and asks a local Nepali-capable language model to answer from them with source and physical-page references. Document contents stay on the local machine.

The current local checkout uses a pre-indexed three-book corpus and a React interface. Source PDFs, model weights, Qdrant storage, and the ingestion cache are excluded from Git; a fresh clone needs locally supplied books and a populated collection. Retrieval and answer quality still depend on OCR quality and model behavior; check generated answers against their cited passages.

## Features

- Browse and ask questions about the fixed Munamadan, Champa, and Shakuntala corpus; arbitrary PDF upload is not offered in the interface.
- Extract page text with PyMuPDF; use Tesseract OCR for scanned or suspicious pages.
- Preserve physical page numbers and extraction-quality/review metadata.
- Apply NFC Unicode normalization and whitespace cleanup while retaining Nepali text.
- Split each page into tokenizer-measured chunks using the embedding model tokenizer.
- Embed documents and questions with `premmm/nepali-embedder-v1`.
- Store normalized 768-dimensional vectors in a persistent local Qdrant collection.
- Retrieve with dense vector search and an in-memory Nepali BM25 index, fuse candidates with reciprocal rank fusion, and preserve clause coverage for multi-part questions.
- Apply three audited, hash- and page-scoped OCR text corrections from `data/corrections/ocr_corrections.jsonl` during ingestion and to retrieved context when needed.
- Build bounded, deduplicated context with citation references; validate returned citation markers and apply a lightweight evidence-support check with abstention behavior.
- Generate locally using `gemma4:e4b` through Ollama and LangChain's `ChatOllama` integration.
- Show citations and source-page references in the React interface; users can open a source PDF and navigate to its physical page when that PDF is available to the frontend.
- Cache extraction and chunking results persistently in SQLite; verify deterministic IDs, exact payload metadata, vector dimensions, finiteness, and normalization before skipping work. Re-ingestion replaces stale chunks only after replacement vectors pass read-back verification.

## Architecture

```mermaid
flowchart LR
    PDF[Three local source books] --> Extract[PyMuPDF page extraction]
    Extract --> OCR{Scanned or suspicious page?}
    OCR -- yes --> Tesseract[Tesseract nep+eng OCR]
    OCR -- no --> PageText[Native page text]
    Tesseract --> PageText
    PageText --> Normalize[NFC and whitespace cleanup]
    Normalize --> Chunk[Page-isolated tokenizer-aware chunks]
    Chunk --> Embed[premmm/nepali-embedder-v1]
    Embed --> Qdrant[(Local Qdrant, 768D)]
    Question[User question] --> NormalizeQ[Same text normalization]
    NormalizeQ --> Embed
    Embed --> Dense[Dense Qdrant search]
    Qdrant --> Dense
    Question --> Sparse[Nepali BM25 search]
    Dense --> Fusion[Dense + sparse RRF; clause-aware retrieval]
    Sparse --> Fusion
    Fusion --> Corrections[Hash/page-scoped OCR corrections]
    Corrections --> Context[Bounded context and citation IDs]
    Context --> LLM[Gemma 4 E4B via local Ollama]
    LLM --> Validate[Citation and evidence checks / abstention]
    Validate --> UI[FastAPI response and React UI]
```

### Component responsibilities

- **PDF extraction and OCR:** `neprag/pdf_loader.py` reads physical pages with PyMuPDF. It profiles native text and runs `tesseract` with Nepali and English language data for pages selected for OCR. OCR and suspicious extraction are marked for review; physical page numbers are one-based.
- **OCR corrections:** `neprag/ocr_corrections.py` loads `data/corrections/ocr_corrections.jsonl`. Corrections are exact and scoped by source filename, PDF SHA-256, physical page, and original text. Ingestion applies them before preprocessing and chunking; query-time correction handles any still-matching retrieved text. Neither path changes the source PDF.
- **Preprocessing and chunking:** `neprag/text_preprocessing.py` performs Unicode NFC normalization and whitespace cleanup. `neprag/chunking.py` uses the loaded embedding tokenizer, keeps chunks within the configured token budget, favors paragraph/sentence boundaries, and never joins separate PDF pages.
- **Embedding and vector storage:** `neprag/embedding.py` wraps the fixed Hugging Face/Sentence Transformers model with LangChain's `HuggingFaceEmbeddings`. It uses CUDA when available (or CPU fallback in `auto` mode), normalized 768-dimensional vectors, and a 256-token maximum. `neprag/qdrant_store.py` persists vectors locally and isolates the versioned Nepali collection from the legacy BGE-M3 collection.
- **Retrieval and ranking:** `neprag/retrieval.py` uses dense Qdrant search and a cached in-memory index from `neprag/sparse_retrieval.py`. `neprag/pipeline.py` fuses dense and BM25 candidate rankings with RRF, searches clauses for multi-part questions, and applies lexical overlap as a tie-break. The sparse index is built from Qdrant payloads at API startup and should be rebuilt after corpus changes.
- **Context, generation, and citations:** `neprag/context_builder.py` selects bounded, deduplicated passages and assigns reference IDs. `neprag/generation.py` sends the question and evidence to a cached LangChain `ChatOllama` client. The context character budget is conservatively bounded against the configured Ollama context window. Citation IDs are built from retrieved passages, and a lightweight support check may abstain; it is not a guarantee of factual correctness.
- **HTTP API and UI:** `neprag/api.py` exposes health, fixed-corpus document listing, PDF retrieval, and chat endpoints. Retrieval and the library are limited to the three approved source files. `frontend/` is a React/TypeScript application built with Vite and PDF.js. Embedded Qdrant starts inside the API process; no separate Qdrant daemon is used.
- **Ingestion cache:** `neprag/ingestion_cache.py` keeps stage outputs in SQLite. Cache keys incorporate PDF content identity and processing/configuration versions. It does not cache embeddings as a substitute for checking the active collection.

## Technology stack

- Python, LangChain Core, LangChain Ollama, LangChain Hugging Face, Sentence Transformers, and Hugging Face Transformers
- FastAPI, Uvicorn, and Pydantic
- Qdrant local persistent storage and SQLite ingestion cache
- PyMuPDF and Tesseract OCR (`nep` and `eng` language data)
- React, TypeScript, Vite, and PDF.js
- `premmm/nepali-embedder-v1` for embeddings
- Ollama model `gemma4:e4b` for local generation

The repository does not contain model weights. Hugging Face caches the embedding model on first use; Ollama manages the configured local generation model. No paid API key is needed for inference.

## Models and storage

### Embeddings

- Model: [`premmm/nepali-embedder-v1`](https://huggingface.co/premmm/nepali-embedder-v1)
- Vector size: 768 dimensions
- Input limit: 256 tokens
- Vectors: normalized
- Device: `NEPRAG_EMBEDDING_DEVICE=auto` selects CUDA when PyTorch can use it and otherwise falls back to CPU; `cuda` and `cpu` are explicit choices.

### Generation

- Model: `gemma4:e4b`
- Runtime: local Ollama API at `http://127.0.0.1:11434`
- Integration: LangChain `ChatOllama`, with one cached client per configuration
- Default context window: 4,096 tokens; output limit: 192 tokens; concurrency: 1
- No cloud inference or external API key is configured by the application.

### Qdrant

The active collection defaults to `neprag_chunks_nepali_v1` and uses 768-dimensional vectors. Its local persistent storage defaults to `data/qdrant/`. The legacy `neprag_chunks` collection contains the old 1,024-dimensional BGE-M3 vectors and is preserved as a backup; the application does not use it. Do not point the Nepali application at that incompatible collection. PDFs, SQLite cache, Qdrant data, and original local files are runtime/local data and are excluded from Git.

## Requirements

- Linux is the documented setup target; macOS/Windows may need different OCR and Ollama installation steps.
- Python with `pip` and virtual-environment support. The active checkout was inspected with Python **3.14.10**. The repository pins Python packages in `requirements.txt` but does not declare a formal `requires-python` range; Python 3.14 is the observed environment, not a portability guarantee for every dependency combination.
- Node.js **20.19 or newer** and npm, as declared by `frontend/package.json`.
- Tesseract with Nepali (`nep`) and English (`eng`) trained data.
- A local Ollama runtime with `gemma4:e4b` available. Ollama selects GPU/CPU placement based on the host; the application uses a conservative 4,096-token context and one concurrent API operation by default.
- The Nepali embedding model weights, cached by Hugging Face, and the Ollama generation model. These are not distributed in this repository.

On Arch Linux, the relevant system packages are available as `python`, `python-pip`, `nodejs`, `npm`, `tesseract`, `tesseract-data-nep`, and `tesseract-data-eng`. Install Ollama using its supported Arch Linux package or installation method. The project was observed with Tesseract 5.5.5 and Node 26.14.0; these are environment observations, not pinned project requirements.

## Installation

From a fresh checkout, install system prerequisites, then create the Python environment and install the pinned backend dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Install the frontend from its lockfile:

```bash
cd frontend
npm ci
cd ..
```

Copy the examples only when you do not already have local environment files. The backend reads environment variables from the shell; it does not automatically load `.env`.

```bash
test -e .env || cp .env.example .env
test -e frontend/.env.local || cp frontend/.env.example frontend/.env.local
```

The backend reads process environment variables; it does **not** load `.env` automatically. The startup examples below export it into the shell. In `.env`, set at least:

```dotenv
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=gemma4:e4b
OLLAMA_TEMPERATURE=0.0
OLLAMA_TOP_P=0.9
OLLAMA_TIMEOUT_SECONDS=180
OLLAMA_MAX_OUTPUT_TOKENS=192
OLLAMA_CONTEXT_WINDOW=4096
OLLAMA_MAX_CONTEXT_CHARS=2800
OLLAMA_PROMPT_RESERVE_TOKENS=768
OLLAMA_KEEP_ALIVE=5m
NEPRAG_GENERATION_CONCURRENCY=1
NEPRAG_EMBEDDING_DEVICE=auto
NEPRAG_EMBEDDING_BATCH_SIZE=8
NEPRAG_CHUNK_SIZE=220
NEPRAG_CHUNK_OVERLAP=40
NEPRAG_QDRANT_COLLECTION=neprag_chunks_nepali
NEPRAG_QDRANT_COLLECTION_VERSION=v1
NEPRAG_RETRIEVAL_MIN_SCORE=0.25
NEPRAG_RETRIEVAL_LEXICAL_WEIGHT=0.20
NEPRAG_INGESTION_CACHE_ENABLED=true
NEPRAG_INGESTION_CACHE_PATH=data/ingestion_cache/cache.sqlite3
```

The full variable examples are in [.env.example](.env.example) and [frontend/.env.example](frontend/.env.example). `NEPRAG_QDRANT_COLLECTION` is the base name; the version is appended, producing `neprag_chunks_nepali_v1` with the defaults. `VITE_API_BASE_URL` is public frontend configuration and defaults to `http://127.0.0.1:8000`; never put secrets in Vite variables.

## Run locally

Use three terminals from this checkout. Embedded Qdrant starts with FastAPI and has no separate startup command. Ensure Ollama is running and `ollama list` shows `gemma4:e4b`; do not pull the model automatically as part of app startup. Check whether a service is already running before starting another API or Vite process.

**Terminal 1 — Ollama** (skip if the Ollama service is already running):

```bash
ollama serve
```

If Gemma 4 E4B has not already been installed, obtain it separately with `ollama pull gemma4:e4b`. Model installation may require a large download and is intentionally not triggered by NepRAG.

**Terminal 2 — FastAPI and local Qdrant:**

```bash
cd "/path/to/NepRAG"
set -a; source .env; set +a
source .venv/bin/activate
uvicorn neprag.api:app --host 127.0.0.1 --port 8000
```

On first startup, Hugging Face may need to download the embedding model if it is not cached. Health and API documentation are available at `http://127.0.0.1:8000/health` and `http://127.0.0.1:8000/docs`.

**Terminal 3 — React development server:**

```bash
cd "/path/to/NepRAG/frontend"
npm run dev
```

Open `http://127.0.0.1:5173`. The frontend API base defaults to `http://127.0.0.1:8000`.

## Use the application

1. Open the frontend and select Munamadan, Champa, or Shakuntala from the book collection. The current working copy has them indexed locally; a fresh clone does not include the PDFs or Qdrant data.
2. Choose a question in Nepali or English and submit it. The current API handles each question independently; the displayed conversation history is not sent as model context.
3. Read the answer and any abstention. The model is prompted to ground its answer in retrieved passages, and unsupported or invalid-citation output may be rejected, but answers still require human review.
4. Select a citation to open the corresponding PDF and navigate to its one-based physical page.
5. Use the document library to browse the three indexed books.

### Verified Muna Madan demo question

For a reproducible first check, ask:

> मदन हलासाको नजिक पुग्दा कति समय बितेको थियो, र मदन गएको कति महिनापछि मुना आफ्नो पर्खाइबारे चिन्ता गर्छिन्?

The reviewed evidence is in `munamadan.pdf`, physical pages 23 and 26 (chunk indices 35 and 40). The expected facts are that Madan reached near Halasa after one month and that Muna expresses concern after six months. A prior live `/chat` trace returned those two citations and a grounded Nepali answer; this historical success does not guarantee every run. The opt-in live regression check is `tests/test_live_munamadan_demo.py`.

## Evaluation

### Live retrieval

The Checkpoint 9B retrieval report is a historical baseline from the earlier four-book, 1,107-point corpus. It evaluated 30 questions from [`evals/datasets/archive/retrieval_quality_expanded_v2.jsonl`](evals/datasets/archive/retrieval_quality_expanded_v2.jsonl) with the then-current score cutoff (`0.25`) and lexical reranker (weight `0.20`). Its metrics are not results for today's three-book corpus.

| Metric on 24 answerable questions | Result |
|---|---:|
| Recall@1 | 0.542 |
| Recall@3 | 0.625 |
| Recall@5 | 0.625 |
| Recall@10 | 0.625 |
| MRR@10 | 0.569 |

Recall@k is the share of answerable questions with at least one labeled relevant passage in the first k retrieved results. MRR@10 averages the reciprocal rank of the first relevant result, assigning zero when none appears in the first 10. The historical report's latency is retrieval latency, not generation latency or end-to-end answer time.

The report also found 3 of 6 unanswerable questions were fully rejected by the score cutoff; three retained passages were manually judged not to answer their prompts. The test set is small, and source/page matching can overstate exact evidence-text coverage: the report notes 23 of 25 evidence snippets matched their labeled chunks. These retrieval metrics are not answer accuracy.

The later 73-question Phase 3 experiment evaluated dense, BM25, hybrid ranking, and final context coverage on a three-book snapshot. Integrated hybrid retrieval achieved Recall@10 of 0.736, but all labeled evidence survived context selection for only 0.434 of answerable questions. It is documented in [`evals/reports/phase3_completion_report.md`](evals/reports/phase3_completion_report.md); per-question results are in [`evals/results/retrieval/phase3_hybrid_pipeline_results.json`](evals/results/retrieval/phase3_hybrid_pipeline_results.json).

### Live answer quality

The Gemma 4 live smoke sample is saved at [`evals/reports/generation/gemma4_e4b_live_sample_report.md`](evals/reports/generation/gemma4_e4b_live_sample_report.md), with raw responses in [`evals/results/generation/gemma4_e4b_live_sample.json`](evals/results/generation/gemma4_e4b_live_sample.json). It sent five sequential questions through the actual FastAPI `/chat` endpoint. Three of four answerable questions had their expected source/page/chunk in the assembled context and citations; the multi-part Munamadan question failed in that earlier run. The unanswerable question abstained correctly. Mean end-to-end latency was about 1.25 seconds. A later Phase 3 live check answered that known multi-part question with citations to physical pages 23 and 26 in 7.2 seconds; both results are retained separately. These small samples are diagnostic, not general accuracy estimates.

The Checkpoint 12 release brief reports a later answer-quality run with **3/10 answerable questions fully supported, 7/10 answerable questions abstained, 2/2 unanswerable questions correctly abstained, and accurate returned citations**. The brief names `evals/checkpoint9b_phase6_quality_report.md` as the supporting artifact, but that report is absent from this checkout, so those later-run figures cannot be independently checked against per-question records here. They are attributed to the release brief, not to a fresh run in this checkpoint.

The available [`evals/reports/archive/checkpoint9b_live_rag_report.md`](evals/reports/archive/checkpoint9b_live_rag_report.md) documents a different, earlier Phase 5 attempt: its first request timed out after about 120.28 seconds, no answer/citation was returned, and the other 11 questions were not run. That failed run has no calculable answer or citation accuracy and must not be combined with the later summary above. See also the sampled [`evals/reports/archive/checkpoint8_ocr_ground_truth_audit.md`](evals/reports/archive/checkpoint8_ocr_ground_truth_audit.md) and live integration [`docs/archive/checkpoint11_integration_test_report.md`](docs/archive/checkpoint11_integration_test_report.md).

## Limitations

- The historical NepaliGPT generation reports describe an older provider/model integration and are not Gemma 4 measurements. The Gemma 4 smoke sample is too small to establish general answer quality or latency.
- The lightweight citation and evidence checks reduce some unsupported output but do not prove every claim is correct.
- The 30-question retrieval baseline covers an earlier four-book corpus. The later 73-question Phase 3 experiment covers the three-book snapshot but is still a small evaluation; the 112-question v3 benchmark has not been run end to end.
- Production hybrid retrieval still misses evidence: in Phase 3, all labeled passages survived context selection for 43.4% of answerable questions, and 18 of 20 unanswerable questions received some context. One successful Muna Madan example does not establish broad reliability.
- OCR quality varies by page. Only sampled pages and a small set of corrections were reviewed; other transcription errors may remain.
- The browser-level citation click and actual PDF page-scroll behavior were not fully verified in Checkpoint 11. Rendering and the one-based navigation path were checked, but no interactive browser test was available.
- The latest recorded API unittest run had two failures: one unsupported-route status expectation and one inconsistent delete fixture. The other API tests passed; verify the suite before claiming an all-green build. Historical Checkpoint 11 results are in `docs/archive/checkpoint11_integration_test_report.md`.
- Local use requires the Ollama model, Tesseract language data, and suitable CPU/RAM. Ollama's actual hardware placement and inference latency depend on installed drivers and available VRAM.
- The local corpus is pre-indexed; this repository has no PDF-upload endpoint or documented one-command index rebuild yet. Multi-turn chat history is not sent to the model as context.

## Future improvements

These are proposals, not implemented features:

- Improve Nepali answer fluency and consistency while keeping local inference.
- Strengthen semantic evidence validation and answerable/unanswerable handling.
- Expand and independently review the retrieval and answer evaluation sets.
- Audit and correct OCR on more pages using verified source images.
- Add automated browser coverage for book selection, citation click, and PDF page scrolling.
- Highlight the cited passage within the source page.

## Development checks

Run the frontend production build and focused backend unit tests from the project root:

```bash
cd frontend && npm ci && npm run build
cd ..
source .venv/bin/activate
python -m unittest tests.test_generation tests.test_retrieval tests.test_ocr_corrections tests.test_embedding tests.test_qdrant_store tests.test_ingestion_cache tests.test_chunking.ChunkingUnitTests tests.test_context_builder -v
```

The repository uses Python's standard `unittest`. The complete discovery command is `python -m unittest discover -s tests -v`, but it includes integration tests that may require local PDFs and Tesseract language data. The last recorded API suite had two failures; see the preserved [`docs/archive/checkpoint11_integration_test_report.md`](docs/archive/checkpoint11_integration_test_report.md) for older integration findings and [`docs/archive/final_project_release_report.md`](docs/archive/final_project_release_report.md) for the historical release audit.
