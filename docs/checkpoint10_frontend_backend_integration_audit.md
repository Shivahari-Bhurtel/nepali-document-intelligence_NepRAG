# Checkpoint 10, Phase 1: Frontend and Backend Integration Audit

**Audit target:** `/home/shiva/Downloads/NepRAG 3/NepRAG 2` (the active VS Code workspace)

**Scope:** Read-only investigation plus this report. No application source, configuration, Qdrant data, indexes, or evaluation data were changed. No frontend or backend services were started.

## Evidence and confidence

This audit is based on the active checkout's source, package manifests, requirements, tests, and local tool/runtime metadata. Statements marked **Verified** come directly from inspected implementation or local metadata. **Not exercised** means the integration was not run end-to-end because the instructions prohibit starting services. The Desktop checkout is a separate directory and was not used for this report.

## 1. Project structure overview

- `frontend/`: React/TypeScript application, Vite configuration, lockfile, components, PDF.js viewer, and browser persistence.
- `neprag/`: FastAPI application plus PDF extraction/OCR, preprocessing, chunking, embedding, Qdrant storage, retrieval, context construction, generation, and ingestion cache modules.
- `tests/`: Python `unittest` coverage for the API, pipeline, PDF loader, Qdrant, retrieval, generation, and supporting modules. `tests/test_api.py` uses a mocked pipeline and FastAPI `TestClient`.
- `data/`: existing local Qdrant database, SQLite ingestion cache, upload storage, and OCR correction data. These are local runtime data, not API source code.
- `evals/` and `scripts/`: retrieval/QA datasets, evaluation results/reports, and runner scripts.
- Root configuration: `requirements.txt`, `.env.example`, `.env`, `.gitignore`, and `README.md`. `frontend/.env.example` configures the public API URL. There is no `docs/` directory yet in this checkout.

## 2. Frontend framework and architecture

**Verified:** The frontend is React 19 with TypeScript, built and served by Vite 8 (`frontend/package.json`, `frontend/vite.config.ts`, `frontend/src/main.tsx`). PDF rendering is implemented with `pdfjs-dist`; icons use `lucide-react`. CSS is in `frontend/src/styles.css`.

`App.tsx` owns document refresh, upload queue, health state, chat threads, selected document/page, PDF cache, and API orchestration. `api.ts` is the HTTP adapter. UI is divided across `WelcomeScreen`, `DocumentLibrary`, `DocumentUpload`, `ChatWorkspace`, `SourceCitation`, `DocumentViewer`, `DocumentToolbar`, and `Sidebar`.

The frontend starts independently with `cd frontend && npm run dev`; Vite is configured to bind `127.0.0.1:5173` with `strictPort: true`. It is independent as a development server, but backend-dependent features need FastAPI. `VITE_API_BASE_URL` defaults to `http://localhost:8000` and may be overridden by `frontend/.env.local` (Vite environment variable; never a secret).

**Local checks:** Node.js `v26.14.0` satisfies the declared `>=20.19.0` requirement. `frontend/node_modules` is present. The lockfile is checked in. `npm run build` is available, but was not run because this task is limited to creating the audit report.

## 3. Existing frontend functionality

| Feature | Classification | Evidence and limitation |
|---|---|---|
| PDF file picker, drag/drop, multiple selection, extension/type, empty-file, size, duplicate-name and duplicate-queue checks | Implemented and functional at the UI/API-call level | `DocumentUpload.tsx`; backend independently validates extension, PDF signature, and size. Duplicate checks are filename-based, not content-based. |
| Upload byte progress and queued/processing/completed/failed UI, retry and dismiss | Implemented but incomplete | `uploadPdfWithProgress()` in `api.ts`; `App.runSingleUpload()`. Progress measures transfer only. “Processing” is inferred after the browser finishes sending bytes; there is no server-side progress/status endpoint. |
| Multiple PDFs | Implemented but incomplete | UI starts one XHR per selected file. Backend can accept each separately. Backend's shared operation lock serializes pipeline operations, so requests queue rather than ingest in parallel. No batch API. |
| Indexed document inventory, filtering, refresh, open/close tabs, delete | Implemented and functional for API-managed/indexed records | `DocumentLibrary.tsx`, `Sidebar.tsx`, `App.refreshDocuments()`. Delete requires a backend `document_id`; UI reports when identity is missing. |
| Chat send, source scope, answer/error display, loading indicator | Implemented and functional at the request/response level | `ChatWorkspace.tsx` and `App.handleSendMessage()`. The answer request sends only the current question and optional source. |
| Conversation list/history and local persistence | Implemented but incomplete | `workspaceStorage.ts` persists threads/messages in localStorage. The API receives no history, so previous turns are displayed but do not inform subsequent answers. |
| Nepali UI and answer text rendering | Implemented and functional as text rendering | React renders Unicode text; starter prompts and interface include Devanagari. OCR quality remains dependent on the backend's OCR/model results. |
| Citation markers, source filename, physical page, printed folio, quality/review indicator | Implemented and functional for returned metadata | `SourceCitation.tsx` displays citations and review flags; citations are built from the backend schema. |
| Citation click opens document and jumps to page | Implemented but incomplete | `App.handleJumpToCitation()` matches exact source then filename and sets `physical_page`; `DocumentViewer` scrolls to the corresponding PDF.js page. Works when the appropriate PDF is available and the page is in range. A citation with no physical page can only fall back to page 1. |
| PDF download/retrieval for uploaded docs | Implemented and functional for backend-uploaded PDFs | Frontend requests `GET /documents/{document_id}/pdf`; backend only serves a file within its configured upload root. |
| Preview for pre-indexed PDFs outside upload storage | Implemented but incomplete | UI prompts user to attach a local PDF; browser caches it in IndexedDB. Backend has no general filesystem PDF serving endpoint. |
| Citation passage highlighting | Missing | Viewer renders page canvases and can find text by page, but citations carry no passage offsets and no passage highlight is implemented. |
| Responsive layout, empty/loading/error states | Implemented and functional at the UI level | Responsive CSS breakpoints at 1080px and 820px; empty and loading states in library/viewer/chat; API errors are displayed. Runtime appearance was not browser-tested. |

## 4. Backend API inventory

**Base address:** `http://localhost:8000` (README documents `127.0.0.1:8000`; both resolve locally). Default FastAPI/Uvicorn port is 8000. `uvicorn neprag.api:app --reload` is the documented command. `/docs` and `/openapi.json` are generated by FastAPI.

The actual `neprag/api.py` routes were inspected and the app module was imported without starting its lifespan/server. The routes present are:

| Method and path | Request | Successful response and behavior |
|---|---|---|
| `GET /health` | None | `{status, generation_status, ollama_status}`. `status` is `ok` if the API handled the call; generation availability is checked against `{LLAMA_CPP_BASE_URL}/models` with a 2-second timeout. `ollama_status` is a compatibility alias, despite the configured engine being llama.cpp. |
| `POST /documents/upload` | `multipart/form-data`, required field `file` | HTTP 201 and `{source, filename, page_count, empty_page_count, chunk_count, upserted_point_count, extraction_method_counts}`. Saves to a unique `NEPRAG_UPLOAD_DIR/<upload-uuid>/` directory and synchronously runs `ingest_pdf()` before returning. |
| `GET /documents` | None | `{documents, count}`. Documents aggregate Qdrant payload metadata: `{document_id, source, filename, chunk_count, indexed_page_count}`. Includes indexed sources that may not be managed uploads. |
| `GET /documents/{document_id}/pdf` | Path ID | Returns `application/pdf` only when the stored source is under the configured upload directory and still exists. Other indexed corpus files return 404/unavailable. |
| `DELETE /documents/{document_id}` | Path ID | `{deleted: true, document_id}`. Deletes matching Qdrant points; deletes the PDF file only if it is under the upload directory. |
| `POST /chat` | JSON `{question: string, source?: string}`; question must be nonblank and max 10,000 chars | `{question, answer, citations, source_references, retrieval_metadata, model_name, response_metadata}`. Optional `source` is an exact source-path filter. Each request is an independent QA pipeline call. |

Each citation includes `{reference_id, source, source_filename, physical_page, printed_page, chunk_index, extraction_method, extraction_quality, review_required, quality_flags, score}`. `physical_page` comes from one-based PDF loader metadata (`page_number + 1` in `pdf_loader.load_pdf()`); printed folio is separate and may be null.

The API uses `HTTPException` JSON error bodies of the form `{detail: string}`. Observed mappings in implementation: upload invalid extension/signature `415`, oversized upload `413`, processing/validation failure `422`, ingestion internal failure `500`; document list/lookup/delete availability errors `503`; unknown document/PDF `404`; chat invalid request/pipeline values `422`, generation unavailable `503`, generation timeout `504`, generation failure `502`, unexpected QA failure `500`. FastAPI request validation also returns `422`.

CORS is enabled by `CORSMiddleware`; defaults allow `http://localhost:5173`, `http://127.0.0.1:5173`, and `http://localhost:3000`, methods `GET, POST, DELETE, OPTIONS`, and all headers. Credentials are disabled. `NEPRAG_CORS_ORIGINS` overrides the list.

Uploads are streamed to disk in 1 MiB reads, capped at 50 MiB by default (`NEPRAG_MAX_UPLOAD_BYTES`), checked for `.pdf` and `%PDF-` signature, and stored under `NEPRAG_UPLOAD_DIR` (default `data/uploads`). The `ingest_pdf()` call is synchronous in the HTTP request lifecycle, moved to a thread pool but not converted into a background job. There is no processing-status endpoint. One process-level `operation_lock` serializes embedding/Qdrant pipeline operations.

Qdrant is an embedded local persistent store under `data/qdrant/`; no separate Qdrant server is required by this implementation. At app startup FastAPI loads the embedding model and opens the configured versioned collection. PDF ingestion uses PyMuPDF and Tesseract `nep+eng` where scanning/suspicious text requires OCR; extraction and indexing results are cached in SQLite at `data/ingestion_cache/cache.sqlite3` by default.

## 5. Frontend/backend compatibility table

| Frontend feature | Expected backend API | Actual backend support | Status | Required action |
|---|---|---|---|---|
| Health indicator | `GET /health` returning service/generation status | Exact route exists; frontend reads `status` and legacy `ollama_status`; backend also returns `generation_status` | Compatible, naming is misleading | No contract fix required. Optionally rename frontend's Ollama label to llama.cpp or read `generation_status`. |
| Upload PDF | `POST /documents/upload`, multipart `file`, progress/result | Exact route/field/201 response match; both sides default to 50 MiB | Compatible | No contract fix required. Add server status/polling only if asynchronous processing is desired. |
| Document list | `GET /documents` -> `{documents,count}` | Exact shape and fields match | Compatible | None. Treat old non-uploaded records as potentially preview-unavailable. |
| PDF preview for managed upload | `GET /documents/{id}/pdf` -> PDF bytes | Exact route exists; constrained to upload root | Compatible for managed uploads | None for uploaded docs. Provide local attachment flow for corpus records as already present. |
| Delete document | `DELETE /documents/{id}` -> deleted flag | Exact method/path and `deleted` field; backend additionally returns `document_id` | Compatible | None. UI already requires an ID. |
| Ask question | `POST /chat`, JSON `{question, source?}` | Exact method/path/body. Response fields line up with `types.ts` | Compatible | None for single-turn QA. Decide whether history should be sent if multi-turn context is a requirement. |
| Citation/source mapping | Citation `source`, `source_filename`, `physical_page`, etc. | Backend serializes same fields; context builder uses PDF metadata `page` | Compatible | Preserve exact source matching; filename fallback can be ambiguous for same-name documents. |
| Page jump | Physical page from citation to viewer page index | Backend page values and PDF.js `getPage(n)` are both one-based; viewer labels pages from 1 | Compatible | No off-by-one conversion should be added. Validate page exists in the attached PDF; no passage highlighting data exists. |
| Error presentation | JSON `{detail}` | Backend uses FastAPI `{detail}`; frontend extracts string detail and falls back to HTTP status | Compatible | None for current errors. |
| API URL and CORS | Frontend origin on Vite and API base 8000 | Frontend defaults `localhost:8000`; Vite binds `127.0.0.1:5173`; backend CORS permits both localhost and 127.0.0.1:5173 | Compatible with current defaults | Keep origins synchronized if Vite port/host changes; `strictPort` means 5173 conflict fails rather than selecting another port. |
| Long upload/chat operations | Browser waits for HTTP response | Upload endpoint waits for all ingestion; chat can wait for local generation (configured server timeout 120s) | Implemented but operationally risky | Test realistic scanned PDFs and slow model output. Add job/status or explicit timeout UX only if needed. |

**Contract result:** No blocking endpoint, HTTP-method, upload-field, chat-body, or successful-response mismatch was found between `frontend/src/api.ts`/`types.ts` and `neprag/api.py`. Backend support for PDF retrieval and deletion exists even though the README's short endpoint list omits these routes.

## 6. Missing and incomplete functionality

- No backend ingestion job ID or processing-status endpoint. The UI can show upload byte percentage, then an indeterminate “processing” label while the synchronous request remains open.
- No backend conversation/session/history schema; local chat threads are UI persistence only, and the model receives only the current prompt/context.
- No citation passage offsets or PDF text-layer highlight; navigation is page-only.
- No backend PDF retrieval for indexed files stored outside `NEPRAG_UPLOAD_DIR`; the UI requires a manually attached local copy to preview them.
- No end-to-end browser tests are present in the inspected project structure. Python API tests mock ingestion/QA; they do not prove the real browser-to-service workflow.
- Upload duplicate prevention is based on filename. Identical PDF bytes under another filename can reach the server; backend document identity is content-hash-based, so repeat-content/different-name uploads may overwrite Qdrant metadata to the latest source path while leaving an older stored upload file behind. This needs a product decision/test, not an assumed API mismatch.
- The frontend health/settings copy labels the model service “Ollama”; actual backend generation calls llama.cpp's OpenAI-compatible API. This is a label mismatch, not a request failure.

## 7. Integration blockers and risks

### Critical for local operation

1. **Backend startup prerequisites:** FastAPI lifespan loads the Hugging Face embedding model and opens the configured Qdrant collection before serving requests. Model cache/network access, Python imports, and writable Qdrant/cache/upload paths must be available.
2. **Generation service:** QA requires a running llama.cpp server at `http://127.0.0.1:9931/v1` and the configured GGUF file. `/health` can report generation unavailable while the API itself is up; chat then returns 503/504.
3. **Python environment drift:** README specifies Python 3.12, while the active `.venv` is Python 3.14.10. FastAPI app import succeeded and installed runtime distribution metadata includes the pinned app libraries, but the environment has no `pip`, and compatibility of every OCR/embedding path under 3.14 has not been exercised. This is a reproducibility risk, not proof that runtime is broken.
4. **Long synchronous ingestion:** A large/scanned PDF may keep the browser XHR open for minutes. There is no polling/resume mechanism. The API's 50 MiB limit is enforced on both UI and server.
5. **Current port assumptions:** Frontend expects API port 8000; Vite is strict on port 5173; llama.cpp defaults to 9931. A conflicting process prevents the corresponding service from binding.

### Important but not launch blockers

- Multiple frontend uploads can be sent together, but backend pipeline work is serialized by one lock; throughput is sequential and no status per stage is available.
- Chat uses non-streaming generation, so frontend shows a loading indicator until the complete response. The generation timeout default is 120 seconds.
- Same-content/different-filename uploads are not reliably deduplicated at the UI layer as described above.
- Citation page jumps assume the displayed/attached PDF is the same physical file version as the indexed source. Filename fallback can select the wrong document if filenames collide; source path matching is preferred.
- OCR `review_required` flags are surfaced, but OCR errors can still yield low-quality text; the UI cannot repair or highlight the original passage.
- Qdrant is embedded; do not launch a separate Qdrant service for this code path.

## 8. Local execution requirements

**Verified installed/present:** Node `v26.14.0`; frontend dependencies under `frontend/node_modules`; Python venv at `.venv/` with Python `3.14.10`; active environment distribution metadata includes FastAPI, Uvicorn, PyMuPDF, qdrant-client, langchain modules, Torch, Transformers, and sentence-transformers; `llama-server` is on PATH; configured model file exists at `/home/shiva/AI-Models/NepRAG/nepaligpt-2.0-q4_k_m.gguf`; Tesseract `5.5.5` and both `eng` and `nep` trained data are available. The project already contains `data/qdrant/` and `data/ingestion_cache/`.

**Documented configuration:** Root `.env.example` specifies llama.cpp at `127.0.0.1:9931/v1`, the GGUF path, 120-second generation timeout, embedding device `auto`, Qdrant collection base/version `neprag_chunks_nepali`/`v1`, 50 MiB upload cap, `data/uploads`, and default CORS origins. `frontend/.env.example` sets `VITE_API_BASE_URL=http://localhost:8000`. Application settings are read from process environment; Python does not load `.env` automatically. Do not overwrite the existing `.env`; export its values in the backend/model terminal as shown below.

**Qdrant:** Local embedded persistent database. No separate daemon/start command. **Model:** llama.cpp server is a separate required local process. **Working directory:** backend must run from project root so relative `data/...` settings resolve as intended; Vite runs from `frontend/`.

## 9. Exact recommended startup commands

These commands are documented recommendations only; no service was started during this audit. Use three terminals from the active project checkout.

**Terminal 1: local llama.cpp generation service**

```bash
cd "/home/shiva/Downloads/NepRAG 3/NepRAG 2"
set -a
source .env
set +a
llama-server -m "$LLAMA_CPP_MODEL" \
  --host 127.0.0.1 --port 9931 -c 1024 -ngl 12 -b 128 -ub 64 -t 6
```

This assumes the existing `.env` has the model settings shown in `.env.example`. The model path is verified present. Do not start a second server if port 9931 is already occupied.

**Terminal 2: FastAPI backend**

```bash
cd "/home/shiva/Downloads/NepRAG 3/NepRAG 2"
set -a
source .env
set +a
source .venv/bin/activate
uvicorn neprag.api:app --host 127.0.0.1 --port 8000 --reload
```

Expected API docs: `http://127.0.0.1:8000/docs`. No separate Qdrant command is required. Backend startup may load/cache the embedding model before it becomes ready.

**Terminal 3: Vite frontend**

```bash
cd "/home/shiva/Downloads/NepRAG 3/NepRAG 2/frontend"
npm run dev
```

Expected frontend URL: `http://127.0.0.1:5173`. Vite binds this address and fails on a port conflict because `strictPort` is enabled. API URL defaults to `http://localhost:8000`; current CORS configuration allows the Vite origin.

**Optional verification after approved startup:** Open `/docs`, check `GET /health`, load the frontend, list documents, upload a small representative PDF, then ask a question and click a citation. This audit did not execute those live checks.

## 10. Minimal proposed integration sequence

Preserve the existing UI/design. Since API contracts already align, integration should begin with a small live smoke test before any contract edits.

| Stage | Likely files | Change and expected behavior | Test |
|---|---|---|---|
| 1. Frontend API configuration | `frontend/src/api.ts`, `frontend/.env.example`, optionally `frontend/vite.config.ts` | Confirm a single localhost API base and choose matching host/port; preserve default config unless deployment requires an override. | Start services after approval; inspect browser network requests and verify CORS preflight/`GET /health`. |
| 2. PDF upload integration | `frontend/src/api.ts`, `frontend/src/components/DocumentUpload.tsx`, `frontend/src/App.tsx`; backend changes only if tests reveal a contract defect | Keep multipart `file`; test validation, transfer progress, success and backend `{detail}` failures. No known contract change required. | Upload valid, empty, non-PDF, over-limit, and representative PDF; verify status, response, and server file. |
| 3. Document processing/status integration | `frontend/src/App.tsx`, `frontend/src/types.ts`, `frontend/src/components/DocumentUpload.tsx`; `neprag/api.py` only if adding a job API is explicitly approved | Current request waits through indexing and UI uses indeterminate processing state. Initially test this behavior; add job/status only if real PDFs make the open request unreliable. | Observe upload duration on a small native-text and scanned PDF; verify `/documents` refresh after completion. |
| 4. Chat integration | `frontend/src/api.ts`, `frontend/src/App.tsx`, `frontend/src/components/ChatWorkspace.tsx`, `frontend/src/types.ts` | Keep `POST /chat` request/response mapping; align health label with llama.cpp. Decide separately whether multi-turn history is a requirement; current backend is single-turn. | Ask in Nepali and English, scoped and unscoped; test empty input and offline/timeout/error display. |
| 5. Citation and PDF viewer integration | `frontend/src/App.tsx`, `frontend/src/components/SourceCitation.tsx`, `frontend/src/components/DocumentViewer.tsx`, `frontend/src/components/DocumentLibrary.tsx`; likely no backend edit | Preserve one-based `physical_page` without subtracting one. Confirm downloaded PDF identity matches indexed source. Passage highlighting would require backend offsets and viewer text-layer work, but is not necessary for page navigation. | Cite first, middle, and final pages; test null/out-of-range page and duplicate filename; compare displayed physical page with actual PDF. |
| 6. Error handling and loading states | `frontend/src/api.ts`, `frontend/src/App.tsx`, upload/chat components | Verify transport errors, HTTP `{detail}`, stalled upload, and long chat behavior. Improve only observed deficiencies; keep existing visual design. | Stop/unavailable dependency cases after controlled test setup; exercise retry, dismiss, and loading completion. |
| 7. Full localhost testing | Existing `tests/test_api.py`, `tests/test_pipeline.py`; add focused frontend/API tests only if needed | Run current backend suite and a browser smoke test against the three local services and existing Qdrant collection. Do not re-index existing PDFs just to validate the UI. | `python -m unittest discover -s tests -v`; `cd frontend && npm run build`; manual upload/list/chat/citation/delete check with a disposable test PDF. |

## 11. Files likely to change during a future approved integration

**Expected to need little or no API-contract change:**

- `frontend/src/api.ts` and `frontend/src/types.ts` for API URL/typing refinements or an optional health-field naming correction.
- `frontend/src/App.tsx` for orchestration, upload completion, current chat thread behavior, and citation selection.
- `frontend/src/components/DocumentUpload.tsx` for observed processing/loading behavior.
- `frontend/src/components/ChatWorkspace.tsx` and `frontend/src/components/SourceCitation.tsx` for chat/citation behavior.
- `frontend/src/components/DocumentViewer.tsx` and `frontend/src/components/DocumentLibrary.tsx` for PDF preview and page validation.
- `frontend/.env.example` only if the agreed localhost configuration changes.

**Only if live testing finds a backend capability gap:** `neprag/api.py` for asynchronous ingestion status or other explicitly approved API changes; `neprag/pipeline.py` only if execution behavior must change. Current endpoint contracts do not require backend changes for basic upload/list/chat/page-citation integration.

Do not modify `frontend/src/styles.css` for the integration unless a functional issue demonstrably requires a UI adjustment; the existing design should be preserved.

## 12. Final readiness assessment

**Ready for a controlled integration smoke test; not yet verified as a complete running application.** The frontend is already wired to all principal backend operations, successful request/response schemas align, CORS defaults and ports match, and physical page numbering is consistently one-based. Local Node, frontend dependencies, llama.cpp executable/model, OCR language data, Python app imports, and local Qdrant/cache data are present.

The main uncertainties are not endpoint compatibility: actual service startup and first-run embedding availability were not tested; the active Python venv is 3.14 rather than the documented 3.12 and lacks `pip`; long synchronous ingestion has no server-side status reporting; and pre-indexed non-upload PDFs require manual local attachment for preview. No frontend redesign or wholesale backend integration work is indicated. The next implementation step should be the three-process localhost smoke test, followed by only the targeted fixes it exposes.
