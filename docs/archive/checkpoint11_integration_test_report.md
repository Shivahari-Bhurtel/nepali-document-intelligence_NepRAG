# NepRAG Checkpoint 11 — Full Application Integration Test Report

**Project:** `/home/shiva/Downloads/NepRAG 3/NepRAG 2`<br>
**Date:** 2026-12-08<br>
**Scope:** Live local API smoke tests, frontend API/component fixture tests, build and focused backend tests. No Desktop checkout was accessed.

## Summary

Existing localhost services were reused; no duplicate service was started. The frontend and API build/run, upload and document management work through the live HTTP interface, and the frontend API adapter parses live health, document-list, and chat responses. The temporary test document was deleted and the original four-document inventory was restored.

Live Nepali chat for the temporary scanned page returned an honest abstention with a source reference to the correct temporary PDF and physical page 1. It did not return a citation, so a real model-generated citation could not be clicked during this run. Citation display was verified with an isolated React fixture. The PDF.js navigation contract was checked in source for one-based page handling, but actual scrolling could not be browser-tested because this environment has no browser or browser automation package.

## Services and inventory

| Check | Result | Evidence |
|---|---|---|
| Frontend at `http://127.0.0.1:5173` | **PASS** | Vite listener active; page returned HTTP 200. |
| FastAPI at `http://127.0.0.1:8000` | **PASS** | `/health` returned `status=ok`, `generation_status=available`. |
| llama.cpp at `http://127.0.0.1:9931` | **PASS** | `/health` returned HTTP 200. Existing server reused. |
| Active document inventory | **PASS** | `/documents` returned the same four original PDFs before and after the test. Their counts sum to 1,107 chunks. |
| CORS from Vite origin | **PASS** | Upload preflight returned HTTP 200 and allowed `http://127.0.0.1:5173`. |
| Browser UI rendering and JavaScript console | **PARTIAL** | Vite served HTML and the production bundle built; no browser executable/automation is installed, so the UI was not opened interactively. |

The application uses embedded local Qdrant in the FastAPI process; there is no separate Qdrant daemon. The configured collection is `neprag_chunks_nepali_v1` with 768-dimensional vectors. The running API opened it successfully and listed the existing corpus. No direct inspection or changes to legacy vectors were performed.

## Upload, document management, and chat

The smoke test created a temporary one-page copy of physical page 10 from `champa_print.pdf`, named `checkpoint11-smoke.pdf`. The original PDF was not changed.

| Check | Result | Evidence |
|---|---|---|
| Multipart PDF upload | **PASS** | `POST /documents/upload` returned HTTP 201; OCR processed one page into 3 chunks. |
| Processing result and inventory refresh data | **PASS** | Response included filename, page count, chunk count, upsert count, and source; `/documents` showed the test document. |
| Uploaded PDF retrieval | **PASS** | `GET /documents/{id}/pdf` returned HTTP 200, `application/pdf`, 57,761 bytes. |
| Known-content Nepali question against uploaded PDF | **PARTIAL** | `POST /chat` returned HTTP 200 and an honest abstention. `source_references` identified `checkpoint11-smoke.pdf`, physical page 1. No answer citation was emitted. This is a model/OCR/support result, not a frontend request or parsing error. |
| Sequential second chat request | **PASS** | A second unanswerable Nepali question returned HTTP 200 and an abstention. |
| Live frontend API adapter | **PASS** | Vite SSR loaded the actual `frontend/src/api.ts`; `getHealth()` and `getDocuments()` parsed live responses, and `askQuestion()` parsed an actual chat response with string answer and citation array. |
| Temporary document deletion | **PASS** | DELETE by the exact temporary document ID returned HTTP 200. The final document inventory returned to the same four originals. |
| Original corpus data | **PASS** | No original document was deleted; final filenames/counts match the pre-test inventory. |

## Citations and PDF navigation

| Check | Result | Evidence |
|---|---|---|
| Live model citation | **PARTIAL** | The live chat returned no citation. The retrieved source reference had the right temporary filename and page 1, but no answer citation to click. |
| Citation chip rendering | **PASS — fixture** | Server-rendered the existing `SourceCitation` component with a known citation fixture; verified filename, physical page, folio, OCR review flag, and clickable chip markup. |
| Inline citation marker rendering | **PASS — fixture** | Server-rendered `AnswerTextWithCitations` with `उत्तर [1]`; verified the numbered citation button markup. |
| Source-reference fallback | **PASS — fixture** | With no answer citations and one source reference, verified the “Retrieved context references” chip is rendered with the physical page. |
| Page-number mapping | **PASS — code contract fixture** | `App.handleJumpToCitation` passes `physical_page` to the viewer without offset; `DocumentViewer` uses that same page number for its page node and `pdfDoc.getPage(pageNumber)`. Both sides are one-based. |
| Interactive PDF page scroll after a click | **NOT TESTED** | No browser is available. Fixture rendering and the one-based navigation path were checked, but the actual browser click/scroll was not exercised. |
| Pre-indexed corpus PDF preview URL | **PASS — expected limitation** | API returned 404 `Stored PDF is unavailable.` for a corpus file outside the managed upload directory. The frontend retains its manual local-PDF attachment path. |

## Error handling

| Case | Result | Evidence |
|---|---|---|
| Invalid PDF extension | **PASS** | Live upload returned HTTP 415 with `Only PDF uploads are supported.` |
| Empty chat question | **PASS** | Live API returned HTTP 422 validation details. Frontend API fixture maps non-string validation details to `Request failed (422)`. |
| Unknown document deletion | **PASS** | Live API returned HTTP 404 `Document not found.`; frontend API fixture surfaced the message. |
| Backend unavailable | **PASS — fixture** | Rejected `fetch` fixture produced the frontend’s readable “Could not reach the ज्ञानसेतु API” message. The actual running backend was not stopped. |
| Unavailable uploaded-PDF URL | **PASS — fixture and live route** | Live corpus PDF request returned 404; frontend API fixture surfaced `Stored PDF is unavailable.` |
| Frontend crash on transport/HTTP failures | **PARTIAL** | API adapter errors are caught and mapped; actual UI rendering during these failures was not browser-tested. |

## Test commands and results

- `npm run build` — **PASS** (TypeScript and Vite build). Vite emitted its existing warning that the minified JavaScript chunk exceeds 500 kB.
- `PYTHONDONTWRITEBYTECODE=1 ./.venv/bin/python -m unittest tests.test_generation -q` — **PASS**, 27 passed, 1 existing opt-in test skipped.
- Vite SSR fixture script — **PASS** for citation chip, inline marker, source-reference fallback, frontend API error messages, and source-level page-number contract.
- Live HTTP smoke test — **PASS/PARTIAL as classified above**.
- `git diff --check` on the active integration files — **PASS**.
- `tests.test_api.ApiTests.test_chat_preserves_answer_citations_and_source_filter` — **BLOCKED/TIMED OUT**, not passed. A 12-second bounded run with `faulthandler.dump_traceback_later(5)` shows the main thread blocked at `starlette.testclient.TestClient.__enter__()` in `tests/test_api.py:setUp` (line 66), waiting for the AnyIO `BlockingPortal` to start. The test never reached the `/chat` route. The exact cause of portal startup blocking was not established in this Python 3.14 environment; live API route checks succeeded independently. It was not retried.
- Interactive browser testing — **NOT TESTED** because no browser binary or browser automation dependency is installed.

## Data integrity and cleanup

- Temporary upload point set was created only for this smoke test, then deleted through the exact document ID returned by `/documents`.
- Temporary PDF file under `/tmp` and its managed upload copy were removed.
- Final `/documents` inventory is the original four PDFs / 1,107 chunks.
- Original PDFs, OCR correction manifest, evaluation ground truth, migration backup, and legacy collection were not intentionally modified.
- No full-corpus ingestion or re-indexing was run.
- Existing uncommitted Git changes were preserved; no commit or push was made.

## Files changed for Checkpoint 11

- `docs/archive/checkpoint11_integration_test_report.md` (this report)

No application code change was required by the observed live integration tests. Checkpoint 10’s already-uncommitted frontend/API-label and localhost configuration changes remain intact.

## Remaining limitations

- The real model abstained on the temporary scanned page and did not produce a live citation. This is a retrieval/OCR/model/support outcome; the frontend preserved the response and exposed the retrieved source reference correctly.
- Actual browser selection/drag-drop, loading indicators, React console output, citation click, and PDF page scroll remain unverified without a browser. Component markup was rendered as an isolated fixture.
- The API unit-test harness blocks in AnyIO portal startup before handling a request; live HTTP tests provide integration evidence but do not replace that unit test.
- The existing synchronous upload endpoint has no server-side progress endpoint; frontend processing state remains indeterminate after byte transfer.

Checkpoint 11 testing is complete. No portfolio polishing or later checkpoint work was started.
