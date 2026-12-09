# NepRAG

NepRAG is a locally run Nepali PDF question-answering application. It indexes Nepali documents, retrieves passages relevant to a question, and asks a local Nepali-capable language model to answer from those passages with source and physical-page references. This makes long Nepali books and scanned documents searchable without sending document contents to a paid inference API.

The project is a working portfolio prototype. Retrieval, document upload and management, local generation, and a React interface are implemented. Evaluation shows useful retrieval on a small dataset, alongside answer abstentions and OCR limitations described below; it is not a production-grade or universally reliable answer system.

## Features

- Upload PDFs through the web interface and manage indexed documents.
- Extract page text with PyMuPDF; use Tesseract OCR for scanned or suspicious pages.
- Preserve physical page numbers and extraction-quality/review metadata.
- Apply NFC Unicode normalization and whitespace cleanup while retaining Nepali text.
- Split each page into tokenizer-measured chunks using the embedding model tokenizer.
- Embed documents and questions with `premmm/nepali-embedder-v1`.
- Store normalized 768-dimensional vectors in a persistent local Qdrant collection.
- Retrieve by vector similarity and rerank candidates using a small lexical-overlap signal.
- Apply four audited, hash- and page-scoped OCR text corrections to retrieved context; stored PDFs, extraction cache, and indexed vectors are not rewritten by this correction overlay.
- Build bounded, deduplicated context with citation references; validate returned citation markers and apply a lightweight evidence-support check with abstention behavior.
- Generate locally using NepaliGPT-2.0 Q4_K_M through llama.cpp's OpenAI-compatible HTTP API.
- Show citations and source-page references in the React interface; users can open a source PDF and navigate to its physical page when that PDF is available to the frontend.
- Cache extraction and chunking results persistently in SQLite; verify Qdrant point presence before skipping repeated indexing work.

## Architecture

```mermaid
flowchart LR
    PDF[PDF upload] --> Extract[PyMuPDF page extraction]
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
    Embed --> Retrieve[Qdrant semantic retrieval]
    Qdrant --> Retrieve
    Retrieve --> Corrections[Hash/page-scoped OCR correction overlay]
    Corrections --> Rerank[Lexical overlap reranking]
    Rerank --> Context[Bounded context and citation IDs]
    Context --> LLM[NepaliGPT-2.0 via local llama.cpp]
    LLM --> Validate[Citation and evidence checks / abstention]
    Validate --> UI[FastAPI response and React UI]
```

### Component responsibilities

- **PDF extraction and OCR:** `neprag/pdf_loader.py` reads physical pages with PyMuPDF. It profiles native text and runs `tesseract` with Nepali and English language data for pages selected for OCR. OCR and suspicious extraction are marked for review; physical page numbers are one-based.
- **OCR correction overlay:** `neprag/ocr_corrections.py` loads the small JSONL correction manifest. During question answering it applies exact corrections only when source filename, PDF SHA-256, physical page, and original text match. The correction overlay changes retrieved context for that request; it does not rewrite the source PDF, extraction cache, or Qdrant payload.
- **Preprocessing and chunking:** `neprag/text_preprocessing.py` performs Unicode NFC normalization and whitespace cleanup. `neprag/chunking.py` uses the loaded embedding tokenizer, keeps chunks within the configured token budget, favors paragraph/sentence boundaries, and never joins separate PDF pages.
- **Embedding and vector storage:** `neprag/embedding.py` wraps the fixed Hugging Face/Sentence Transformers model with LangChain's `HuggingFaceEmbeddings`. It uses CUDA when available (or CPU fallback in `auto` mode), normalized 768-dimensional vectors, and a 256-token maximum. `neprag/qdrant_store.py` persists vectors locally and isolates the versioned Nepali collection from the legacy BGE-M3 collection.
- **Retrieval and reranking:** `neprag/retrieval.py` normalizes and embeds the query with the same model, searches Qdrant, applies the configured cosine-score cutoff, then reranks candidates by lexical overlap.
- **Context, generation, and citations:** `neprag/context_builder.py` selects bounded, deduplicated passages and assigns reference IDs. `neprag/generation.py` sends the context and question to the local llama.cpp server through a reusable LangChain-compatible model client. It rejects unknown citation IDs and may abstain when there is no context or the answer fails its lightweight support check. This validation is not a guarantee of factual correctness.
- **HTTP API and UI:** `neprag/api.py` exposes health, upload, document management, PDF retrieval, and chat endpoints. `frontend/` is a React/TypeScript application built with Vite and PDF.js. Embedded Qdrant starts inside the API process; no separate Qdrant daemon is used.
- **Ingestion cache:** `neprag/ingestion_cache.py` keeps stage outputs in SQLite. Cache keys incorporate PDF content identity and processing/configuration versions. It does not cache embeddings as a substitute for checking the active collection.

## Technology stack

- Python, LangChain Core, LangChain Hugging Face, LangChain Qdrant, Sentence Transformers, and Hugging Face Transformers
- FastAPI, Uvicorn, and Pydantic
- Qdrant local persistent storage and SQLite ingestion cache
- PyMuPDF and Tesseract OCR (`nep` and `eng` language data)
- React, TypeScript, Vite, and PDF.js
- `premmm/nepali-embedder-v1` for embeddings
- `universalml/NepaliGPT-2.0`, using an externally obtained Q4_K_M GGUF file and llama.cpp for generation

The repository does not contain the embedding model weights or the GGUF generation model. The embedding model is downloaded/cached by Hugging Face on first use unless it is already available locally. The GGUF file must be obtained separately and configured locally. No paid API key is needed for inference.

## Models and storage

### Embeddings

- Model: [`premmm/nepali-embedder-v1`](https://huggingface.co/premmm/nepali-embedder-v1)
- Vector size: 768 dimensions
- Input limit: 256 tokens
- Vectors: normalized
- Device: `NEPRAG_EMBEDDING_DEVICE=auto` selects CUDA when PyTorch can use it and otherwise falls back to CPU; `cuda` and `cpu` are explicit choices.

### Generation

- Model family: `universalml/NepaliGPT-2.0`
- Runtime file: Q4_K_M GGUF, stored outside this repository
- Inference: local llama.cpp server using its OpenAI-compatible `/v1` API
- No cloud inference or external API key is configured by the application.

### Qdrant

The active collection defaults to `neprag_chunks_nepali_v1` and uses 768-dimensional vectors. Its local persistent storage defaults to `data/qdrant/`. The legacy `neprag_chunks` collection contains the old 1,024-dimensional BGE-M3 vectors and is preserved as a backup; the application does not use it. Do not point the Nepali application at that incompatible collection. PDF uploads, SQLite cache, Qdrant data, and original local PDFs are runtime/local data and are excluded from Git.

## Requirements

- Linux is the documented setup target; macOS/Windows may need different OCR and llama.cpp installation steps.
- Python with `pip` and virtual-environment support. The active checkout was inspected with Python **3.14.10**. The repository pins Python packages in `requirements.txt` but does not declare a formal `requires-python` range; Python 3.14 is the observed environment, not a portability guarantee for every dependency combination.
- Node.js **20.19 or newer** and npm, as declared by `frontend/package.json`.
- Tesseract with Nepali (`nep`) and English (`eng`) trained data.
- A local llama.cpp build/runtime compatible with the machine and the GGUF model. CUDA is optional for embeddings; llama.cpp GPU offload depends on how llama.cpp was built and its server flags.
- The Nepali embedding model weights and the NepaliGPT-2.0 Q4_K_M GGUF model. These are not distributed in this repository.

On Arch Linux, the relevant system packages are available as `python`, `python-pip`, `nodejs`, `npm`, `tesseract`, `tesseract-data-nep`, and `tesseract-data-eng`. Install llama.cpp using a build appropriate for your hardware. The project was observed with Tesseract 5.5.5 and Node 26.14.0; these are environment observations, not pinned project requirements.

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

Copy the examples only when you do not already have local environment files. Edit the backend `.env` to set the real GGUF path; do not replace an existing `.env`.

```bash
test -e .env || cp .env.example .env
test -e frontend/.env.local || cp frontend/.env.example frontend/.env.local
```

The backend reads process environment variables; it does **not** load `.env` automatically. The startup examples below export it into the shell. In `.env`, set at least:

```dotenv
LLM_PROVIDER=llama_cpp
LLAMA_CPP_BASE_URL=http://127.0.0.1:9931/v1
LLAMA_CPP_MODEL=/absolute/path/to/nepaligpt-2.0-q4_k_m.gguf
LLAMA_CPP_TEMPERATURE=0.1
LLAMA_CPP_TIMEOUT_SECONDS=120
LLAMA_CPP_MAX_OUTPUT_TOKENS=64
LLAMA_CPP_MAX_CONTEXT_CHARS=800
NEPRAG_EMBEDDING_DEVICE=auto
NEPRAG_QDRANT_COLLECTION=neprag_chunks_nepali
NEPRAG_QDRANT_COLLECTION_VERSION=v1
NEPRAG_RETRIEVAL_MIN_SCORE=0.25
NEPRAG_RETRIEVAL_LEXICAL_WEIGHT=0.20
NEPRAG_INGESTION_CACHE_ENABLED=true
NEPRAG_INGESTION_CACHE_PATH=data/ingestion_cache/cache.sqlite3
NEPRAG_MAX_UPLOAD_BYTES=52428800
NEPRAG_UPLOAD_DIR=data/uploads
```

The full variable examples are in [.env.example](.env.example) and [frontend/.env.example](frontend/.env.example). `NEPRAG_QDRANT_COLLECTION` is the base name; the version is appended, producing `neprag_chunks_nepali_v1` with the defaults. `VITE_API_BASE_URL` is public frontend configuration and defaults to `http://127.0.0.1:8000`; never put secrets in Vite variables.

## Run locally

Use three terminals from this checkout. Embedded Qdrant starts with FastAPI and has no separate startup command. **Check whether a service is already running before starting it; do not launch a second llama.cpp, API, or Vite process on the same port.**

**Terminal 1 — llama.cpp** (skip if the intended model is already serving on port 9931):

```bash
cd "/path/to/NepRAG"
set -a; source .env; set +a
./scripts/start_llama_server.sh
```

The launcher defaults to the existing local NepaliGPT GGUF, one inference slot, a 2,048-token context, batch size 64, and micro-batch size 16. One slot matches NepRAG's serialized chat path and avoids allocating unused concurrent contexts. The smaller batches reduce temporary workspace, while the 2,048-token context leaves room for the rendered RAG prompt and answer. Set `LLAMA_CPP_MODEL`, `LLAMA_CPP_PORT`, `LLAMA_CPP_GPU_LAYERS`, or `LLAMA_CPP_THREADS` to override the local defaults. The GGUF is loaded by llama.cpp, not downloaded by NepRAG.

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

1. Open the frontend and upload a PDF. Ingestion is performed as part of the upload request; wait for it to finish before asking about the document. Upload progress reflects file transfer, while processing completion is reported when the request returns.
2. Choose a question in Nepali or English and submit it. The current API handles each question independently; the displayed conversation history is not sent as model context.
3. Read the answer and any abstention. The model is prompted to ground its answer in retrieved passages, and unsupported or invalid-citation output may be rejected, but answers still require human review.
4. Select a citation to open or attach the corresponding PDF and navigate to its one-based physical page. Existing corpus PDFs outside the managed upload directory may need to be attached locally in the interface; the backend only serves uploaded PDFs stored under its upload root.
5. Use the document library to view and delete indexed documents. Deleting an uploaded document removes its matching indexed points and its managed upload file; it does not delete arbitrary original PDFs outside the upload directory.

## Evaluation

### Live retrieval

The latest saved live retrieval report is [`evals/checkpoint9b_live_retrieval_report.md`](evals/checkpoint9b_live_retrieval_report.md). It evaluated 30 questions from `evals/retrieval_quality_expanded_v2.jsonl`: 24 answerable and 6 labeled unanswerable, against the 1,107-point, 768-dimensional active collection. Each query used a fresh embedding and the production score cutoff (`0.25`) and lexical reranker (weight `0.20`). Relevance was matched using expected source filename and physical page, plus chunk index when specified.

| Metric on 24 answerable questions | Result |
|---|---:|
| Recall@1 | 0.542 |
| Recall@3 | 0.625 |
| Recall@5 | 0.625 |
| Recall@10 | 0.625 |
| MRR@10 | 0.569 |

Recall@k is the share of answerable questions with at least one labeled relevant passage in the first k retrieved results. MRR@10 averages the reciprocal rank of the first relevant result, assigning zero when none appears in the first 10. Across all 30 questions, the report measured median retrieval latency of 0.0109 seconds and mean of 0.0110 seconds in that run. This is retrieval latency, not generation latency or end-to-end answer time.

The report also found 3 of 6 unanswerable questions were fully rejected by the score cutoff; three retained passages were manually judged not to answer their prompts. The test set is small, and source/page matching can overstate exact evidence-text coverage: the report notes 23 of 25 evidence snippets matched their labeled chunks. These retrieval metrics are not answer accuracy.

### Live answer quality

The Checkpoint 12 release brief reports a later answer-quality run with **3/10 answerable questions fully supported, 7/10 answerable questions abstained, 2/2 unanswerable questions correctly abstained, and accurate returned citations**. The brief names `evals/checkpoint9b_phase6_quality_report.md` as the supporting artifact, but that report is absent from this checkout, so those later-run figures cannot be independently checked against per-question records here. They are attributed to the release brief, not to a fresh run in this checkpoint.

The available [`evals/checkpoint9b_live_rag_report.md`](evals/checkpoint9b_live_rag_report.md) documents a different, earlier Phase 5 attempt: its first request timed out after about 120.28 seconds, no answer/citation was returned, and the other 11 questions were not run. That failed run has no calculable answer or citation accuracy and must not be combined with the later summary above. See also the sampled [`evals/checkpoint8_ocr_ground_truth_audit.md`](evals/checkpoint8_ocr_ground_truth_audit.md) and live integration [`docs/checkpoint11_integration_test_report.md`](docs/checkpoint11_integration_test_report.md).

## Limitations

- NepaliGPT can abstain even when relevant material was retrieved; successful answer generation and citation production are not consistent enough to treat answers as authoritative.
- The lightweight citation and evidence checks reduce some unsupported output but do not prove every claim is correct.
- Retrieval was evaluated on only 30 questions from four local PDFs. It does not establish general Nepali QA performance.
- OCR quality varies by page. Only sampled pages and a small set of corrections were reviewed; other transcription errors may remain.
- The browser-level citation click and actual PDF page-scroll behavior were not fully verified in Checkpoint 11. Rendering and the one-based navigation path were checked, but no interactive browser test was available.
- Checkpoint 11's targeted API unit test blocked during Starlette/AnyIO `TestClient` portal startup before reaching its route. Its live HTTP checks and other focused tests are reported separately in `docs/checkpoint11_integration_test_report.md`.
- Local use requires the model files, Tesseract language data, and suitable CPU/RAM; CUDA acceleration depends on installed drivers/frameworks. llama.cpp server flags must match the host's available VRAM.
- Upload processing is synchronous from the user's perspective, and there is no server-side ingestion progress endpoint. Multi-turn chat history is not used as model context.

## Future improvements

These are proposals, not implemented features:

- Improve Nepali answer fluency and consistency while keeping local inference.
- Strengthen semantic evidence validation and answerable/unanswerable handling.
- Expand and independently review the retrieval and answer evaluation sets.
- Audit and correct OCR on more pages using verified source images.
- Add automated browser coverage for upload, citation click, and PDF page scrolling.
- Highlight the cited passage within the source page.

## Development checks

Run the frontend production build and focused backend unit tests from the project root:

```bash
cd frontend && npm ci && npm run build
cd ..
source .venv/bin/activate
python -m unittest tests.test_generation tests.test_retrieval tests.test_ocr_corrections tests.test_embedding tests.test_qdrant_store tests.test_ingestion_cache tests.test_chunking.ChunkingUnitTests tests.test_context_builder -v
```

The repository uses Python's standard `unittest`. The complete discovery command is `python -m unittest discover -s tests -v`, but it includes integration tests that may require local PDFs and Tesseract language data. The API `TestClient` test also blocked during AnyIO portal startup in the documented Python 3.14 environment; see [`docs/checkpoint11_integration_test_report.md`](docs/checkpoint11_integration_test_report.md). See [`docs/final_project_release_report.md`](docs/final_project_release_report.md) for the release audit and exact validation performed for this documentation checkpoint.
