# NepRAG Checkpoint 8 — OCR and Ground-Truth Audit

## Scope and safety

This is a sampled visual audit, not a page-by-page inspection of the full 689-page corpus. It compares original PDF page renderings with the persistent extraction/chunk cache and the Checkpoint 7 30-question evaluation artifacts. It does not modify source PDFs, the SQLite cache, either Qdrant collection, application code, or historical evaluation results.

The active Python 3.14 environment could not import `pymupdf`; the project `.venv/bin/python` is a symlink to `/usr/bin/python` and has the same missing dependency. The local llama.cpp endpoint at `127.0.0.1:9931` was not reachable in this session. For that reason, this report uses the persisted cache/evaluation artifacts for text-level checks and does not claim fresh Qdrant or generation runs.

## Extraction pipeline inspected

Inspected `neprag/pdf_loader.py`, `neprag/chunking.py`, `neprag/embedding.py`, `neprag/pipeline.py`, `neprag/ingestion_cache.py`, `neprag/qdrant_store.py`, `tests/test_pdf_loader.py`, `tests/test_chunking.py`, `tests/test_ingestion_cache.py`, and the retrieval evaluation script/datasets/results.

- PDF pages are read with PyMuPDF. The loader profiles the native text layer once and reuses the retained page text in its output pass.
- Empty native text pages with images or drawings are sent to OCR. Document/page corruption checks can also trigger OCR on suspect native text.
- OCR uses Tesseract `nep+eng`, PSM 6, rendered at 300 DPI. No grayscale, threshold, deskew, or other image preprocessing is applied.
- OCR results are marked `review_required=true`; extraction metadata carries the physical 1-based PDF page, extraction method/quality, OCR language, and any confirmed printed folio.
- OCR text then goes through Unicode/whitespace preprocessing and token-aware per-page chunking. The ingestion cache stores extracted pages, preprocessed pages, and chunks with configuration-versioned keys. The Qdrant stage is separate; cache state does not itself prove vectors exist.
- The four source PDFs have no usable native text layer in the sampled/indexed corpus. Their non-empty indexed pages are OCR-derived, so there was no native-text page available to sample. Blank pages are represented as `none` rather than silently OCRed.

## Original PDFs and visually inspected pages

All four expected PDFs are present under `data/raw/`.

| PDF | Visually inspected physical pages | Findings |
|---|---|---|
| `champa_print.pdf` | 1, 5, 10, 24, 30, 45 | Cover title is missed by OCR on p1; p5 is visibly blank. p10 has meaningful OCR word substitutions. p24 has a matra omission (`निद्रा` read as `निदा`). p30 and p45 preserve the evaluation evidence correctly. |
| `LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf` | 1, 2, 81, 89, 138, 227, 377 | Cover/title extraction is poor on p1; p2 visibly contains title and full author. p377 is blank. Evaluated passages on p81, 89, 138 and 227 are visually supported. |
| `sahityaras-aananda-sataka.pdf` | 1, 3, 15, 19, 24 | Evaluated stanzas are present. The p1 printed `दुःख` is cached with ASCII colon as `दु:ख`; p24 is short but contains a complete stanza, not an empty extraction. |
| `sahityaras-prithviraj-chauhan.pdf` | 1, 60, 158, 185 | Evaluated passages are visually supported. p158 is a short but meaningful couplet; p1 OCR includes a spurious token (`TS`) elsewhere on the page. |

The evaluated evidence pages were all visually inspected: 17 distinct PDF/page pairs cover all 24 answerable QA records (including the two-page multi-section question). Five additional pages were inspected for cover, blank-page, or short-page behavior. These findings must not be generalized to every page.

## OCR findings

### Clear defects with an effect on text fidelity

- **Champa p10:** the printed passage says that Champa went out “उफ्रँदै, नाच्दै”; cached OCR has `उपलँदै`. It also garbles words nearby. The question's answer (“she went out jumping and dancing”) remains grounded, but the old expected evidence copied the OCR error.
- **Champa p24:** printed `निद्रा` is cached as `निदा`. The answer “she could not sleep” is still clear from context; the exact expected evidence had a missing मात्रा.
- **Shakuntala p2:** the printed author is `लक्ष्मीप्रसाद देवकोटा`; the cached page text truncates it at `देवकोट`. The authorship answer is still clear visually, but the previous evidence string was incomplete.
- **Ananda p1:** printed `दुःख` is represented in OCR/cache as `दु:ख` (ASCII colon in place of Devanagari visarga). Meaning is not changed, but the string is not source-faithful.
- **Cover OCR:** Champa p1 visibly says `चम्पा` but its extraction is mostly noise plus the author; Shakuntala p1 visibly contains the title but the extraction is only a few tokens. For Champa the following title page also does not reliably restore the title. This can hurt title-based search even though it does not invalidate the authorship ground truth.
- Additional OCR noise appears in poems (for example, isolated Latin-like tokens in otherwise Devanagari text). The sampled valid answer passages remained readable and grounded.

### Pages not considered OCR failures

Champa p5 and Shakuntala p377 are visually blank and have no extracted text. The short Ananda p24 and Prithviraj p158 pages contain visible, meaningful stanzas/couplets and the cache holds that content. Short text alone is not evidence of lost content.

### Targeted OCR experiment

On the Champa and Shakuntala cover pages, fresh Tesseract runs at 300 DPI using PSM 3, 6, 11 and 12 did not recover the missing title reliably. This was a small qualitative experiment only; no CER/WER was computed because no transcription reference set exists. It does not justify a global DPI or preprocessing change. There is no demonstrated before/after quality or latency gain for body-page preprocessing.

## Review of all 30 ground-truth records

The original dataset has 30 items: 24 answerable and 6 unanswerable. All expected evidence page images were visually checked, and a standard-library audit against the cached chunk JSON found all 25 old evidence snippets in the stated source/page/chunk after ignoring whitespace and Unicode format controls. That automated match only proves consistency with cached OCR; it does not prove the OCR transcription matches print.

| Evaluation IDs | Source page/chunk | Visual evidence status |
|---|---|---|
| `champa-mirror-song`, `champa-mirror-paraphrase` | Champa p30 c76 | Answer and evidence visually correct. |
| `champa-author` | Champa p1 c0 | Author visually correct; cover title missed by extraction, but this question asks authorship. |
| `champa-wedding-night` | Champa p24 c60 | Answer/page/chunk correct; corrected evidence spelling from `निदा` to printed `निद्रा`. |
| `champa-escape`, `champa-letter-time` | Champa p45 c119 | Answer and evidence visually correct. |
| `champa-grandfather` | Champa p10 c18 | Answer/page/chunk correct; corrected source-faithful evidence from OCR's `उपलँदै` to printed `उफ्रँदै`. |
| `shak-author` | Shakuntala p2 c1 | Authorship/page/chunk correct; corrected truncated evidence to full printed author name. |
| `shak-name`, `shak-palace` | Shakuntala p138 c250; p89 c158 | Answer and evidence visually correct. |
| `shak-friends` | Shakuntala p81 c144 | Names and passage visually present; retained the existing evidence spelling because the scan typography makes the anusvara conjunct ambiguous at this sampled scale. |
| `shak-gautami` | Shakuntala p227 c417 | Answer and evidence visually correct. |
| `ananda-opening-image`, `ananda-multi-section` | Ananda p1 c0; p15 c14 | Meaning correct; corrected p1 evidence to printed `दुःख` spelling. The p15 passage is visually correct. |
| `ananda-nectar` | Ananda p3 c2 | Answer and evidence visually correct. |
| `ananda-flame` | Ananda p15 c14 | Answer and evidence visually correct. |
| `ananda-sun` | Ananda p19 c18 | Answer and evidence visually correct. |
| `prithviraj-title`, `prithviraj-addressee`, `prithvi-sarga`, `prithvi-forest` | Prithviraj p1 c0 | All answer claims and source location visually correct. OCR has unrelated noise elsewhere on page. |
| `prithvi-warrior` | Prithviraj p60 c59 | Answer and evidence visually correct. |
| `prithvi-delhi` | Prithviraj p185 c184 | Answer and evidence visually correct. |

The six unanswerable items were checked against all four cached extraction texts using their named concepts/terms: current Prime Minister, 2024 Olympics (Nepali/English), Champa university/graduation, Nobel award/year for Shakuntala, and first publication year for Ananda-Shatak. No supporting passages were found. The Ananda PDF cache contains no publication/edition wording. This is a term-based corpus check, not proof that every possible paraphrase is absent; the two current-affairs prompts are unanswerable from this fixed literary corpus rather than timeless facts.

## Corrected dataset version

Created `evals/datasets/archive/retrieval_quality_expanded_v2.jsonl`, preserving all 30 question IDs, questions, answers, answerability labels, pages, chunks, and historical rows. It corrects only printed evidence transcription for Champa p10, Champa p24, Shakuntala p2, and Ananda p1. The original expanded dataset and all Checkpoint 7 result files remain unchanged.

Because these corrections differ from the cached OCR, the corrected evidence will not text-match the current indexed chunk verbatim until extraction/chunks/vectors are deliberately corrected. No re-indexing was done. Do not treat Checkpoint 7 historical metrics as metrics against v2.

## Champa intermittent false abstention trace

Checkpoint 7's recorded traces show the correct Champa p30 c76 passage was indexed and retrieved; one dense run placed it sixth, lexical reranking moved it to first, and the context builder selected the passage. The recorded cosine score was about 0.774 (score ordering and reranked ordering are separate). The previously observed successful live answer cited `champa_print.pdf`, physical p30, chunk76. Intermittent failures were reported at generation/lexical citation-support validation, not extraction, indexing, cutoff, or context selection. This session could not reproduce that path because the llama.cpp server is unavailable. It is therefore not supported by this audit to attribute the intermittent abstention to OCR or to lower the relevance threshold.

## Changes, validation, and indexing status

- Application/OCR code changes: none. The small PSM comparison did not recover the cover title, and no robust quality/latency improvement was demonstrated for a broader OCR change.
- Data artifact changes: this report and the source-faithful v2 evaluation dataset only.
- Original PDFs and both Qdrant collections: untouched; no re-indexing, deletion, or vector updates performed. The previously verified counts (1,107 Nepali / 153 legacy) were read before this audit; this session did not reopen Qdrant due missing project Python dependencies.
- Test attempt: `python -m unittest tests.test_pdf_loader` failed at import because `pymupdf` is not installed in active Python 3.14. The project `.venv` resolves to the same system interpreter. No test assertion ran.
- Executed checks: visually rendered and reviewed 22 pages; OCR PSM 3/6/11/12 cover-page comparison; cache JSON audit found 25/25 old answerable evidence snippets in the stated cached source/page/chunk; source-corpus term scan for all six unanswerable prompts. No live retrieval/generation run was possible.
- No CER/WER or OCR accuracy percentage is claimed. No live generation or Qdrant result is claimed.

## Recommended follow-up

After approval, restore the project test environment, then treat the cover-title extraction and the two Champa body-page transcription errors as targeted review candidates. Decide on a source-faithful metadata/OCR correction workflow and an explicitly approved, backed-up re-index before expecting corrected evidence to match active retrieval. Keep retrieval/generation work separate; the Champa false abstention should be debugged with a live trace through generation and citation validation, not by changing OCR thresholds.
