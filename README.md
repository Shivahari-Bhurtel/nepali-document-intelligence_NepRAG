# NepRAG

NepRAG is a Nepali document intelligence project. The goal is to let users ask questions about Nepali and English PDFs and receive grounded answers with page citations.

**Status:** Under development. The document preparation pipeline, semantic search, citation-aware context construction, local Ollama answer generation, FastAPI backend, and a simple React/TypeScript frontend are implemented.

## Current setup

- Python 3.12 virtual environment in `.venv/`.
- Page-level PDF loader using PyMuPDF, Tesseract OCR, and LangChain `Document` objects.
- Separate text preprocessing using conservative NFC and whitespace normalization.
- Page-isolated chunking with LangChain's `RecursiveCharacterTextSplitter`.
- BGE-M3 dense embeddings using LangChain's Hugging Face integration. The full local corpus produced 995 verified dense vectors in the latest experiment.
- Local persistent Qdrant storage for chunk vectors and citation metadata. The initial `neprag_chunks` collection uses 1,024-dimensional cosine vectors.
- Dense semantic search for Nepali and English queries against the stored chunks.
- Citation-aware context construction with a configurable character limit.
- Nepali or English answer generation, following the question language, using Qwen3 4B through Ollama and LangChain's `ChatOllama` integration. The Ollama service must be running locally and the configured model must already be installed.
- FastAPI endpoints for health checks, PDF upload, indexed-document listing, and question answering. One BGE-M3 model and one local Qdrant client are shared for the API process lifetime.
- Vite frontend for question answering with page citations, indexed document browsing, and PDF upload.
- Tesseract 5.5.5 with Nepali (`nep`) language data installed separately through Homebrew.
- The PDFs in `data/raw/` are local test inputs; the loader does not depend on their filenames.
- Native text is checked for invalid Unicode, control characters, and suspicious mixed-script words. OCR results and questionable native text are marked for review.
- Printed folios are set only when page-position or bottom-margin checks corroborate them; otherwise the field stays empty.

## Planned features

- BM25 and hybrid retrieval, plus reranking.

BM25, hybrid retrieval, and reranking integration are planned, not implemented. The frontend and FastAPI backend are local-development interfaces. Qdrant supports dense semantic search and storage.

## Setup

From the project root, create and activate the environment, then install the Python dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Configure local generation with these variables in the terminal, or add them to the existing `.env` file without replacing any existing entries:

```bash
export LLM_PROVIDER=ollama
export OLLAMA_BASE_URL=http://localhost:11434
export OLLAMA_MODEL=qwen3:4b
export OLLAMA_TEMPERATURE=0.1
export OLLAMA_TIMEOUT_SECONDS=120
```

The same values are listed in `.env.example`. If you put them in `.env`, make sure each line uses `NAME=value` syntax, then load them in that terminal:

```bash
set -a
source .env
set +a
```

The application reads `LLM_PROVIDER`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_TEMPERATURE`, and `OLLAMA_TIMEOUT_SECONDS` from the process environment. It does not load `.env` automatically. Start Ollama and confirm the model is installed with `ollama list`. If needed, download it with `ollama pull qwen3:4b`.

## React frontend

The frontend is in `frontend/`. Configure its API address by copying `frontend/.env.example` to `frontend/.env.local` and adjusting it if needed. Vite variables prefixed with `VITE_` are public client configuration; do not put secrets in them.

```bash
cd frontend
npm install
npm run dev
```

Vite serves the frontend at `http://127.0.0.1:5173`. The production bundle can be checked with `npm run build` and previewed with `npm run preview`.

## FastAPI backend

Install the pinned dependencies in the active virtual environment, then run the API from the project root:

```bash
python -m pip install -r requirements.txt
uvicorn neprag.api:app --reload
```

Interactive documentation is available at `http://127.0.0.1:8000/docs`. The API provides `GET /health`, `POST /documents/upload` (multipart field `file`), `GET /documents`, and `POST /chat` (JSON fields `question` and optional exact indexed `source`). Uploads are limited to 50 MiB by default and saved under `data/uploads/`, which is excluded from Git. Configure `NEPRAG_MAX_UPLOAD_BYTES`, `NEPRAG_UPLOAD_DIR`, and `NEPRAG_CORS_ORIGINS` to change those defaults. Export `.env` values into the process environment before launching the server; the project does not load `.env` automatically.

Run the backend and frontend in two terminals. In Terminal 1, from the project root:

```bash
source .venv/bin/activate
uvicorn neprag.api:app --reload
```

In Terminal 2:

```bash
cd frontend
npm run dev
```

The default frontend API URL is `http://localhost:8000`, and the backend allows the default Vite origin `http://localhost:5173`.

Run the loader on a PDF from the project root:

```bash
python -m neprag.pdf_loader data/raw/champa_print.pdf
```

Run the loader checks with:

```bash
python -m unittest discover -s tests -v
```

Preprocess Documents returned by the loader:

```python
from neprag.pdf_loader import load_pdf
from neprag.chunking import chunk_documents
from neprag.text_preprocessing import preprocess_documents
from neprag.embedding import load_embedding_model, embed_chunks

pages = load_pdf("data/raw/champa_print.pdf")
clean_pages = preprocess_documents(pages)
chunks = chunk_documents(clean_pages, chunk_size=800, chunk_overlap=120)
model = load_embedding_model()  # Downloads BAAI/bge-m3 on first run.
vectors = embed_chunks(chunks, model)
```

Store precomputed chunks and vectors in the local Qdrant collection:

```python
from neprag.qdrant_store import open_qdrant, insert_embedded_chunks

client = open_qdrant()  # Persists data under data/qdrant/.
try:
    insert_embedded_chunks(client, chunks, vectors, "data/raw/champa_print.pdf")
finally:
    client.close()
```

Qdrant point IDs and document identities are deterministic. Re-ingesting the same PDF updates the same points; a PDF with different contents gets a different identity even if its filename matches. The local database is generated data and is excluded from Git.

Search the stored chunks with BGE-M3:

```python
from neprag.embedding import load_embedding_model
from neprag.qdrant_store import open_qdrant
from neprag.retrieval import semantic_search

model = load_embedding_model()
client = open_qdrant()
try:
    results = semantic_search("शकुन्तलालाई कहाँ भेटियो?", client, model, top_k=5)
finally:
    client.close()
```

Each result includes the original text, source and page metadata, and a cosine similarity score. To limit search to one indexed PDF, pass its exact stored `metadata.source` path as `source=`.

The command-line loader prints a short preview for each physical PDF page. OCR pages are marked for review. Preprocessing does not improve OCR accuracy; it only normalizes canonical Unicode, whitespace, and nonprinting controls. The chunker processes each physical page separately, so a chunk never spans pages. Its 800-character size and 120-character overlap are starting values for experiments, not tuned settings. The four source PDFs are local test inputs and are not included in Git. Full PDF integration tests OCR the PDFs and can take around 15 minutes on this machine.

## Baseline performance and QA evaluation

The backend writes one-line JSON performance records through Python logging. Records are prefixed with `neprag.performance` and contain stage durations in seconds, document hashes or question request IDs, and counts; question text and PDF contents are not logged. Ingestion records include extraction, OCR (as a subset of extraction), preprocessing, chunking, embedding, Qdrant client setup, insertion, and total time. QA records include query embedding, Qdrant retrieval, context construction, LLM wall time, and total pipeline time. The API also records lock wait/hold and end-to-end `/chat` time. When Ollama supplies timing/token metadata, the QA record includes normalized prompt/generation/model-load times and counts. Cold/warm state is inferred from Ollama's `load_duration` (`>0` is cold, `0` is warm); it is unknown if that field is absent.

The small JSONL benchmark is in `evals/nepali_qa.jsonl`. Its questions, short expected answers, source passage, page, and chunk were checked against page 1 of the local `sahityaras-prithviraj-chauhan.pdf` using a single-page OCR read and the current preprocessing/chunking defaults. The runner does not upload or index files. It requires the source PDF to already be indexed exactly once in the running API's collection:

```bash
source .venv/bin/activate
uvicorn neprag.api:app
```

In another terminal, with the backend's usual Ollama environment configured:

```bash
source .venv/bin/activate
python scripts/run_qa_benchmark.py --api-url http://localhost:8000
```

The runner reports client-observed wall time and whether the expected page/chunk appeared in retrieved context. Compare answers with the expected answers manually; this initial set is too small to establish statistical answer-quality claims. Stage timings, API lock wait, and Ollama metadata are emitted in the backend logs. To measure ingestion, use the ingestion log produced by a normal upload of a PDF that is not already indexed; do not re-upload an indexed PDF solely for timing, since that repeats extraction and embedding work.
