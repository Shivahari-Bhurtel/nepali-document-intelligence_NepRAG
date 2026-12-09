# NepRAG Checkpoint 9 — OCR Correction, Index Integrity, Context Evaluation

## Recovered starting state

- Preserved the pre-existing uncommitted work from Checkpoints 1–8. At the start, Checkpoint 8 had added its audit and `retrieval_quality_expanded_v2.jsonl`; there was no OCR correction implementation.
- The project `.venv` used Python 3.14.10 and initially could not import PyMuPDF. No Python lockfile or `pyproject.toml` exists; `requirements.txt` is the project dependency source of truth.
- After restoring the pinned project requirements, imports succeeded for PyMuPDF 2.2, LangChain Core 1.8.5, LangChain Hugging Face 1.3.0, LangChain Qdrant 1.2.0, Qdrant client 1.15.1, SentenceTransformers 6.3.0, and Torch 2.15.0.
- Tesseract is available with `nep`, `eng`, and `osd` language data.
- Read-only Qdrant inspection before and after implementation showed `neprag_chunks_nepali_v1`: 1,107 points, 768 dimensions; `neprag_chunks`: 153 points, 1,024 dimensions.
- The llama.cpp endpoint at `127.0.0.1:9931` was unavailable. The Hugging Face model cache has no complete model snapshot/weights for `premmm/nepali-embedder-v1`. CUDA is unavailable in this execution environment (`torch.cuda.is_available() == False`; `nvidia-smi` cannot reach a driver).

## OCR correction design and implementation

Added a manual, auditable JSONL correction manifest at `data/corrections/ocr_corrections.jsonl`. Each record binds an exact original substring to a corrected substring using the source filename, source PDF SHA-256, physical page, correction ID, reason, verification source, and manual method. The source PDFs and original extracted-page cache remain unchanged.

`neprag/ocr_corrections.py` validates correction records and applies them only to an exact match on the matching source hash/page. Repeated matches within one chunk fail closed; overlapping chunks on the same physical page can each be corrected. Corrections are idempotent, including prefix fixes such as the missing final vowel in `देवकोट`.

The ingestion pipeline applies corrections to extracted page Documents before preprocessing and token-aware chunking. Its processed-page cache key includes a digest of the correction manifest, so corrected preprocessing/chunks cannot reuse the previous uncorrected cache entries. The extraction cache stays source-faithful.

For a normal re-ingestion after model weights are available, the pipeline reuses stored vectors for unchanged deterministic chunk IDs, embeds only chunks whose IDs/text changed, upserts the complete current chunk set, verifies corrected replacement point IDs, and only then removes stale points scoped to that PDF's content hash from the Nepali collection. A retry also completes stale-point cleanup if a previous attempt upserted replacements but failed during cleanup. The legacy collection is outside this path.

Corrections are also applied to retrieved passages immediately before reranking/context building. This makes the verified wording available to the current RAG context while the vector migration is pending. Citation source/page metadata is retained and the passage remains marked for review with a `manual_ocr_correction` quality flag.

### Corrections recorded

| ID | PDF / physical page | OCR text | Printed text |
|---|---|---|---|
| C9-CHAMPA-P10-01 | `champa_print.pdf`, 10 | `तव चम्पा उपलँदै` | `तब चम्पा उफ्रँदै` |
| C9-CHAMPA-P24-01 | `champa_print.pdf`, 24 | `निदा` | `निद्रा` |
| C9-SHAK-P2-01 | `LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf`, 2 | `लक्ष्मीप्रसाद देवकोट` | `लक्ष्मीप्रसाद देवकोटा` |
| C9-ANANDA-P1-01 | `sahityaras-aananda-sataka.pdf`, 1 | `दु:ख` | `दुःख` |

The v2 dataset preserves the original 30 IDs and labels (24 answerable, six unanswerable). It also corrects the expected answer for `champa-grandfather` to source-faithful `उफ्रँदै र नाच्दै बाहिर निस्किन्` while retaining its source/page/chunk reference. Its four OCR-ground-truth text corrections affect five evidence entries because the Ananda p1 passage is used by two questions.

A read-only Qdrant payload audit found five evidence entries (four physical pages) do not match the stored OCR text before applying the overlay. Applying the manifest to those stored passage payloads made all **25/25 answerable evidence snippets** match their specified source/page/chunk, after conservative Unicode normalization. This checks evidence-text consistency; it is not a semantic answer-quality score.

## Re-indexing and data safety

No Qdrant point was changed in this checkpoint. The required embedder weights are not present as a complete local model snapshot, CUDA is unavailable, and the local generation server is down. I did not generate fake vectors or claim a completed embedding migration.

The next normal ingestion of the three affected PDFs will use the new correction-sensitive cache namespace. Based on current indexed payloads, the corrected spans touch five existing chunk payloads: Champa p10 c18; Champa p24 c59 and c60 (overlapping chunks); Shakuntala p2 c1; and Ananda p1 c0. Text-derived deterministic IDs will change for corrected chunks. The new implementation reuses vectors for unchanged chunks and removes old same-document IDs only after replacement IDs are persisted and verified. Actual chunk boundaries and final changed-point count must be confirmed when re-ingestion runs with the real embedder; no point-count estimate is presented as an executed result.

Qdrant counts remain 1,107 / 153. No collection reset, legacy write, PDF modification, or cache-record overwrite occurred.

## Retrieval and context evaluation

The saved Checkpoint 7 top-10 Qdrant candidate sets were reloaded from the active local collection and evaluated with the v2 labels, current retrieval objects, correction overlay, and lexical reranker weight 0.20. This is an **offline re-evaluation of saved candidates**: it did not regenerate query embeddings or fetch a new candidate set. Metrics were Recall@1 0.542, Recall@3 0.625, Recall@5 0.625, Recall@10 0.625, and MRR@10 0.569 across 24 answerable items. These match the prior saved optimized candidate-set metrics; OCR correction does not establish an embedding retrieval improvement.

A context-size sweep on those same saved 30 candidate sets produced:

| Character cap | Median packed chars | Passages selected | Relevant evidence passages omitted |
|---:|---:|---:|---:|
| 800 | 716.0 | 36 | 5 |
| 1,000 | 798.5 | 46 | 3 |
| 1,200 | 985.0 | 54 | 2 |

This indicates larger character budgets can retain more relevant candidates, but no limit was changed. Character count is not a reliable proxy for Nepali model tokens, and the llama.cpp tokenizer/server was unavailable to verify that larger prompts fit its 1,024-token context with the system prompt and output allowance. Duplicate passages were not a material issue in the saved Checkpoint 7 results.

## Verification

- Passed: `tests.test_ocr_corrections`, `tests.test_qdrant_store`, `tests.test_pipeline`, `tests.test_context_builder`, `tests.test_chunking.ChunkingUnitTests`, `tests.test_ingestion_cache`, and `tests.test_pdf_loader.LoaderHelperTests` — 67 tests passed, one skipped.
- Passed: corrected v2 JSONL structural check: 30 records, 24 answerable, six unanswerable, unique preserved IDs, valid source filenames and physical page ranges.
- Passed: four correction records matched their SHA-bound source PDFs and cached extracted pages; corrections produced expected source-faithful text while leaving original cached text unchanged.
- Passed: Qdrant read-only check before/after: active Nepali 1,107 points / 768 dimensions; legacy 153 points / 1,024 dimensions.
- Passed: `python -m compileall -q neprag tests scripts` and `git diff --check`.
- Blocked: full real-PDF OCR integration tests were attempted, but their all-corpus Tesseract pass exceeded the available execution window and was stopped. Synthetic loader tests passed; Checkpoint 8's 22-page visual audit remains the source for visual verification.
- Blocked: API `TestClient` tests hang during Starlette/AnyIO portal startup in this Python 3.14 environment; a minimal AnyIO worker-thread probe reproduced the hang. No API assertions completed in that attempt.
- Not run: real embedding/re-index, fresh query embedding, live answerable/unanswerable RAG checks. Required embedder weights are missing and llama.cpp is unavailable.

## Changed files in Checkpoint 9

- `data/corrections/ocr_corrections.jsonl` — source-hash/page-bound correction manifest.
- `neprag/ocr_corrections.py` — correction validation and page/retrieval overlays.
- `neprag/pipeline.py` — cache invalidation, page correction, selective vector reuse, replacement verification, and stale-point cleanup on correction ingestion.
- `neprag/qdrant_store.py` — existing-vector reuse and document-scoped stale point removal helpers.
- `tests/test_ocr_corrections.py` — manifest, scope, metadata, idempotence, and ambiguity coverage.
- `tests/test_qdrant_store.py` — vector reuse and stale-point cleanup coverage.
- `evals/datasets/archive/retrieval_quality_expanded_v2.jsonl` — source-faithful evidence and Champa answer correction.
- `evals/reports/archive/checkpoint9_ocr_correction_and_context_report.md` — this report.

## Remaining limitations and next action

The code and tests for a safe, selective correction migration are in place, but the active collection still contains the original OCR vectors. To complete the data migration, restore/cache the actual Nepali embedding model in an environment with appropriate model access, then re-ingest only the three affected PDFs through the normal pipeline. Verify corrected point payloads, vector norms, unchanged-document point IDs, removal of stale same-document IDs, and final collection counts. Once llama.cpp is running, repeat the Champa question and an unanswerable question through the live FastAPI pipeline. Do not change the context cap until generation-token accounting is available.
