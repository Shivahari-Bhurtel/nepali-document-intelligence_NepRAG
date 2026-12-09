# NepRAG Checkpoint 13, Phase 1 — Baseline Audit and Evaluation Dataset Design

**Audit date:** 2026-12-08<br>
**Workspace:** `/home/shiva/Downloads/NepRAG 3/NepRAG 2`<br>
**Scope:** Read-only review of evaluation data, reports, scripts, tests, PDFs and cache metadata. No RAG code, datasets, PDFs, OCR manifest, Qdrant collection, model, or configuration was changed. This report is the only file created for this phase.

## Executive summary

The retrieval baseline is reproducible from a saved fresh live run: 30 questions against the 1,107-point Nepali collection, with fresh query embeddings, score cutoff 0.25, and lexical reranking weight 0.20. On its 24 answerable questions, the report records Recall@1 0.542, Recall@3 0.625, Recall@5 0.625, Recall@10 0.625, and MRR@10 0.569. These are passage-retrieval metrics, not answer accuracy.

The requested later generation figures (3/10 supported answerable answers, 7/10 answerable abstentions, and 2/2 correct unanswerable abstentions) appear in the Checkpoint 12 request, but their named Checkpoint 9B Phase 6 report and per-question result file are absent. They cannot be verified or used for a failure-by-question audit from this checkout. The saved Phase 5 live RAG artifact is a different run: it records one generation timeout and eleven unrun questions, with no returned answers or citations.

The most actionable recorded quality failures are upstream of citation serialization: a relevant passage can be missed by retrieval, or retrieved and then skipped by the bounded context builder. In the most recent local smoke requests (recorded in the preceding conversation but not saved as evaluation artifacts), the Shakuntala author passage was absent from the top ten; the Champa mirror passage ranked first in the saved live retrieval evaluation but the API context contained a different, shorter passage. Both questions consequently received unsupported-answer abstentions. The 800-character context setting also produced a 1,080-token request against a 1,024-token llama.cpp context in a direct diagnostic; the API surfaced an HTTP 502. A temporary 650-character runtime cap removed that request-size failure, but did not fix the two retrieval/context misses.

An expanded benchmark is feasible to curate from the four local PDFs, which contain hundreds of pages. The existing evidence base is not yet sufficient to assert that 100–150 fully audited questions are ready: only 24 answerable questions and six weakly documented unanswerable questions exist, and the OCR audit visually reviewed a sample rather than the entire corpus. Expand only as source pages and negative claims are manually checked.

## 1. Evaluation artifacts and architecture

### Files inspected

- Datasets: `evals/datasets/archive/retrieval_quality_baseline.jsonl`, `evals/datasets/archive/retrieval_quality_expanded.jsonl`, `evals/datasets/archive/retrieval_quality_expanded_v2.jsonl`, and `evals/datasets/nepali_qa.jsonl`.
- Saved results: `evals/results/archive/retrieval_quality_baseline_results.json`, `evals/results/archive/retrieval_quality_expanded_baseline_results.json`, `evals/results/archive/retrieval_quality_expanded_optimized_results.json`, `evals/results/archive/checkpoint9b_live_retrieval_results.json`, and `evals/results/archive/checkpoint9b_live_rag_results.json`.
- Reports: `evals/reports/archive/checkpoint9b_live_retrieval_report.md`, `evals/reports/archive/checkpoint9b_live_rag_report.md`, `evals/reports/archive/checkpoint8_ocr_ground_truth_audit.md`, `evals/reports/archive/checkpoint9_ocr_correction_and_context_report.md`, and `docs/archive/checkpoint11_integration_test_report.md`.
- Code/tests: `evals/scripts/evaluate_retrieval.py`, `evals/scripts/evaluate_checkpoint9b_live.py`, `evals/scripts/run_qa_benchmark.py`, `tests/test_retrieval_evaluation.py`, `tests/test_generation.py`, `tests/test_context_builder.py`, `tests/test_retrieval.py`, and `tests/test_benchmark.py`.
- Source/evidence availability: all four expected PDFs are present under `data/raw/`; `data/corrections/ocr_corrections.jsonl` is present. The OCR audit says 22 pages were visually inspected, not the full corpus.

`evals/checkpoint9b_phase6_quality_report.md` is missing. A repository search also found no alternate Phase 6 quality report or per-question file supporting the 3/10, 7/10, and 2/2 generation summary.

### Question and evidence representation

The v2 JSONL schema uses one JSON object per question:

```json
{
  "id": "unique-question-id",
  "category": "direct-factual",
  "question": "नेपाली प्रश्न",
  "answerable": true,
  "expected_answer": "मानवद्वारा जाँचिएको उत्तर",
  "expected_evidence": [
    {
      "source_filename": "champa_print.pdf",
      "physical_page": 30,
      "chunk_index": 76,
      "evidence": "स्रोतसँग मिलाइएको अंश"
    }
  ]
}
```

Answerable items carry a short expected answer and one or more source/page/chunk/snippet records. Unanswerable items use `answerable: false`, `expected_answer: null`, and an empty evidence list. They do **not** include a reason, identify what information is missing, or describe which corpus content was searched. There is no explicit ambiguous/clarification label or expected behavior.

The separate two-question `evals/datasets/nepali_qa.jsonl` schema has flat `source_filename`, `expected_page`, `expected_chunk_index`, and `evidence` fields. It is for the small API runner, not the 30-question retrieval evaluator.

### Retrieval evaluator behavior

`evals/scripts/evaluate_retrieval.py` performs a Qdrant query for each question using a newly created embedding model and computes rank metrics from returned results. The Checkpoint 9B runner is more directly comparable to production: it generates fresh query embeddings, applies the score cutoff, OCR retrieval overlay, then lexical reranking, and records per-question candidates and latencies. Its saved 2026-12-08 output is a fresh live retrieval run; the Checkpoint 7 values in its report are historical, and the Checkpoint 9 offline comparison uses saved candidate results.

Relevance matching is metadata-based: exact source filename and physical page, plus `chunk_index` when the label supplies one. The evaluator does not require the evidence snippet text to match for a retrieval hit. A question counts as relevant at k if **any** of its labeled evidence items appears by rank k. MRR uses the first matching rank and assigns zero for a miss. Unanswerable questions are omitted from Recall/MRR and evaluated separately by score-cutoff rejection and manual top-passage review. The live evaluator also emits `evidence_complete_at_5`, which requires every labeled evidence item by rank 5; this is important because primary recall can count a multi-passage question after retrieving only one of its passages.

The metric implementation is consistent with these definitions. The saved report's text-snippet audit is separate from ranking: 23 of 25 evidence snippets matched their labeled indexed chunks; the reported mismatches are `shak-friends` (Shakuntala p.81, chunk 144) and `shak-palace` (Shakuntala p.89, chunk 158). Thus metadata recall may overstate exact text evidence.

### Generation evaluator behavior

- `evals/scripts/run_qa_benchmark.py` sends each item to the live `/chat` endpoint with an exact source filter. It prints the answer and expected answer, checks whether the returned source references include the expected page/chunk, checks that returned citation IDs map to a returned source/page, and reports wall latency. It does **not** automatically decide semantic answer correctness or evidence support; it has no unanswerable or ambiguity scoring.
- The 30-question live RAG companion JSON is structured to hold answer, passages, citation IDs, support/correctness, abstention, HTTP status, and latency. In the persisted Phase 5 run, these answer fields are null because generation timed out before a response.
- `tests/test_generation.py` checks prompt construction, citation-ID handling, unsupported claims, abstention and HTTP error handling primarily with fake responses and mocked clients. Its real llama.cpp integration is opt-in (`NEPRAG_RUN_LLAMA_CPP_INTEGRATION=1`) and skipped by default. `tests/test_context_builder.py` verifies page metadata, citation-reference construction, deduplication, and whole-passage omission at a character cap; it does not assess model answer correctness.
- No checked-in generation evaluator/report contains the per-question evidence needed to reproduce the claimed Phase 6 answer-quality percentages.

## 2. Historical retrieval results

The latest saved fresh live retrieval results use `evals/datasets/archive/retrieval_quality_expanded_v2.jsonl`, SHA-256 `4201490f947d081ed28b2a01c74fd9ecf46d5aca28509cdf0c2662809a5ffc61`, against `neprag_chunks_nepali_v1` with 1,107 points / 768 dimensions. The run records `premmm/nepali-embedder-v1` on CUDA, top-k 10, minimum score 0.25, and lexical rerank weight 0.20.

| Answerable set (n=24) | Fresh live result |
|---|---:|
| Recall@1 | 0.542 |
| Recall@3 | 0.625 |
| Recall@5 | 0.625 |
| Recall@10 | 0.625 |
| MRR@10 | 0.569 |
| Retrieval latency, all 30 items | median 0.0109 s; mean 0.0110 s |

Per-source results:

| Source PDF | Answerable questions | R@1 | R@3 | R@5 | R@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|---:|
| `champa_print.pdf` | 7 | 0.714 | 0.714 | 0.714 | 0.714 | 0.714 |
| `LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf` | 6 | 0.333 | 0.667 | 0.667 | 0.667 | 0.444 |
| `sahityaras-aananda-sataka.pdf` | 5 | 0.600 | 0.600 | 0.600 | 0.600 | 0.600 |
| `sahityaras-prithviraj-chauhan.pdf` | 6 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |

The five corrected-page questions score 0.800 Recall@1/3/5/10 and MRR@10. The six labeled unanswerable questions have three fully rejected by the 0.25 cutoff; the other three returned passages manually judged not to answer those questions. The score cutoff alone therefore does not reliably reject unanswerable questions.

Historical comparisons from the same report:

| Evaluation | R@1 | R@3 | R@5 | R@10 | MRR@10 | Result status |
|---|---:|---:|---:|---:|---:|---|
| Checkpoint 7, before lexical reranking | 0.333 | 0.417 | 0.458 | 0.625 | 0.411 | Historical saved run |
| Checkpoint 7, after lexical reranking | 0.542 | 0.625 | 0.625 | 0.625 | 0.569 | Historical saved run |
| Checkpoint 9 offline candidate evaluation | 0.542 | 0.625 | 0.625 | — | 0.569 | Saved candidates, not fresh retrieval |
| Checkpoint 9B live retrieval | 0.542 | 0.625 | 0.625 | 0.625 | 0.569 | Fresh embedding and Qdrant queries |

The fresh result numerically matches the Checkpoint 7 post-reranking result. It does not isolate the effect of OCR migration: the fresh run also changes the query/candidate execution and uses the corrected collection and fixed production cutoff/reranker. The smaller six-answerable pilot (`retrieval_quality_baseline_results.json`) is too small to compare meaningfully with the 24-answerable set.

The earlier expanded offline analysis found context selection discarded nine relevant passages after retrieval at its 800-character limit; after lexical reranking at weight 0.20 it still discarded five relevant passages. This is a separate saved analysis, not a fresh generation run. It demonstrates that retrieval recall and evidence actually supplied to generation are different quantities.

## 3. Historical generation results and failure analysis

### Persisted Phase 5 run

The persisted `evals/results/archive/checkpoint9b_live_rag_results.json` is explicitly marked `blocked_incomplete_live_validation`. It attempted only `champa-grandfather`, returned HTTP 504 after 120.281 seconds, returned no retrieval passages/model answer/citations to the caller, then found both API and llama.cpp unavailable. The remaining nine selected answerable questions and two selected unanswerable questions were not run. The report does not establish why the services exited. They are unrun items, not failed answers.

| Run / question | Expected evidence | Retrieved rank | Reached model context? | Model output | Final result | Stage and confidence |
|---|---|---:|---|---|---|---|
| Phase 5, `champa-grandfather` | `champa_print.pdf`, p.10, c.18 | Not recorded in this request. The separate Checkpoint 9B retrieval run ranked the expected passage 1st after reranking. | Unknown: the API timed out and returned no retrieval/context trace. | No output recorded. | HTTP 504 after 120.281 s. | **Generation timeout confirmed.** Why the server timed out/exited is **unknown**. Do not attribute it to OCR or retrieval based on this artifact. |

### Additional local smoke traces from the preceding local-host launch

These two actual `/chat` responses were observed immediately before this audit and are not saved to a JSON result artifact. The backend had been restarted with a temporary runtime context limit of 650 characters after an 800-character prompt exceeded the llama.cpp 1,024-token window. They are useful diagnostic observations but are not a versioned baseline run.

| Question | Expected evidence | Retrieval and context observation | Model output / app result | Failure stage and evidence |
|---|---|---|---|---|
| `shak-author` — “शाकुन्तल महाकाव्यका लेखक को हुन्?” | Shakuntala PDF, p.2, c.1 | The fresh Checkpoint 9B result has no matching page-2 evidence in its top 10. The live response exposed only p.83, c.147 in context (518 characters); the expected evidence was not supplied. | Nepali insufficient-context abstention, no answer citation, HTTP 200. `unsupported_claim_abstained=true`. | **Retrieval miss confirmed** by the separate fresh result; the support guard then abstained on unrelated context. Top-10 evidence is not in the model context. Query understanding is not established as a cause. |
| `champa-mirror-song` — “चम्पाले फिल्मका गाना कहाँ गुनगुनाउँथिन्?” | Champa PDF, p.30, c.76 | Fresh Checkpoint 9B retrieval placed the expected passage 1st after reranking (dense rank 6). The live context instead contained p.28, c.73 only (578 characters) and reported nine passages skipped over the context limit. | Nepali insufficient-context abstention, no answer citation, HTTP 200. `unsupported_claim_abstained=true`. | **Context selection miss confirmed by the recorded rank/context mismatch.** The expected passage was retrieved but did not reach the model. The whole-passage character cap is the likely immediate cause; the API response reports passages skipped over the limit. |

The same local launch first ran with the default 800-character cap and the `shak-author` chat returned HTTP 502. A direct request using the application's prompt format and an 800-character context was rejected by the running llama.cpp server with HTTP 400: 1,080 prompt tokens exceeded its 1,024-token context. The API log recorded `GenerationRequestError`. After restarting FastAPI with a temporary 650-character cap, the chat endpoint returned HTTP 200. This confirms a context-budget mismatch in the 800-character configuration, but it is distinct from the retrieval/context-selection failures that remained after reducing the cap. The 650-character override was process-local and was not written to project configuration in this phase.

### Checkpoint 11 upload smoke

Checkpoint 11 uploaded a temporary one-page copy of Champa p.10. Its known-content question returned an abstention with a source reference to the temporary file at physical page 1 and no citation. The report did not preserve retrieved passage text or model response metadata. Therefore the responsible stage among OCR, retrieval, context selection, generation, and support/abstention cannot be distinguished from that smoke record. The upload was deleted afterward and the original corpus inventory restored.

### Claimed Phase 6 result

Checkpoint 12's brief states that a later 10-answerable/2-unanswerable run had 3 fully supported answers, 7 answerable abstentions, 2 correct unanswerable abstentions, and accurate returned citations. The supporting Phase 6 report and per-question records are absent here. No IDs, expected passages, ranks, contexts, model text, citations, or latencies are available to analyze those seven abstentions. The percentages must remain **user-supplied but unverified historical claims** until the artifact is recovered; they must not be merged with the Phase 5 timeout or the preceding local smoke traces.

### Failure stages supported by evidence

1. **Retrieval misses** are confirmed for Shakuntala authorship: expected p.2/c.1 was absent from the saved fresh top ten. Reranking cannot promote a passage that was not retrieved.
2. **Context selection** is confirmed for the recent Champa mirror smoke: the expected page ranked first in the saved fresh retrieval result, but only a different page was passed as context. The older saved analysis also records relevant passages discarded under the character cap.
3. **Context-window overflow** is confirmed for the 800-character prompt diagnostic: the request contained 1,080 tokens against a 1,024-token server limit. It was mitigated for the live API process with a temporary lower cap, not with a source/configuration change.
4. **Generation availability/timeout** is confirmed once in the earlier Phase 5 run. The root cause of that server exit remains unknown. Direct llama.cpp generation and later API generation completed in the recovered local run.
5. **Support/abstention behavior** is confirmed in the two 650-character smoke responses: the model/application returned insufficient-context text with no citations after receiving unrelated or non-supporting context. The exact raw model text before the support validator is not preserved, so whether each abstention originated in the model's own response or validator rejection cannot be separated further; the returned metadata indicates the support guard abstained.
6. **Citation validation** is not shown to be a dominant cause in these traces. The failed Phase 5 request returned no citations; recent smoke responses had no citations because they abstained. Unit tests validate citation mapping and invalid-marker abstention, but mock-based tests do not establish live citation quality.
7. **Question understanding** is unproven as a distinct root cause. Do not infer it from the final abstention alone.

## 4. Dataset quality and ground-truth limits

### Current v2 coverage

- 30 items: 24 answerable and 6 unanswerable.
- Answerable question counts by PDF: Champa 7; Shakuntala 6; Ananda Sataka 5; Prithviraj Chauhan 6.
- Answerable categories cover direct facts, poetry details, events/plot, characters/locations, authorship, title, paraphrase, and one multi-section item.
- 23 answerable rows have one evidence unit; one multi-section question has two (Ananda-Sataka p.1 and p.15). Thus most of the set tests one chunk, not synthesis across independent passages.
- Four corrected pages are represented, including Champa p.10/p.24, Shakuntala p.2 and Ananda p.1.
- No exact duplicates were found after NFC normalization, whitespace folding, and case folding. However, several distinct questions reuse the same evidence chunk: four Prithviraj questions share p.1/c.0; the Champa mirror paraphrase pair shares p.30/c.76; other pairs reuse Ananda and Shakuntala chunks. These are correlated examples, not independent evidence coverage. Any train/dev/test split should group by evidence chunk/page to avoid leakage.
- The six negative examples cover three current-affairs prompts and three corpus-specific absence prompts. The JSONL has no reason/missing-information field and does not record a systematic all-four-PDF absence check per item. The OCR audit's term scan is useful evidence but is not an exhaustive proof for every paraphrase.
- There is no explicit ambiguous question class, clarification target, or expected response type.

### OCR and evidence verification

The Checkpoint 8 OCR audit states that 22 original PDF pages were visually reviewed and that the evaluated evidence pages for the then-current 24 answerable items were sampled. It explicitly warns that the audit is not page-by-page across the corpus. Four source-faithful evidence corrections were made in v2 and later migrated selectively. The live retrieval report's independent snippet comparison found 23/25 snippets in their labeled chunks, with Shakuntala p.81/c.144 and p.89/c.158 mismatches. The audit also notes OCR ambiguity on the Shakuntala p.81 text. A future dataset must visually verify each answer's source image and maintain a review note when OCR is uncertain; indexed text alone is not ground truth.

### Existing validation gaps

- `evaluate_checkpoint9b_live._load_dataset` checks fixed item counts, unique IDs, evidence-list presence for answerables, and positive physical pages. It does not check valid corpus filenames, nonempty expected answers/questions/snippets, chunk-index type, evidence snippet inclusion in the labeled chunk, explicit negative reasons, or near-duplicate questions.
- The generic retrieval loader checks required keys, boolean answerability, and an evidence list but does not enforce unique IDs or validate each source/page/snippet in depth.
- Current tests assert 30 rows, 24/6 class counts, unique IDs, positive pages and evidence keys on `retrieval_quality_expanded.jsonl`; they do not validate the v2 file's corrected snippets against the source PDF or indexed payload.
- The live retrieval report does manually compare indexed snippet strings after normalization, but this is not a schema-time validator and does not replace visual source verification.

## 5. Proposed expanded benchmark design

The 100–150 question target is **feasible as a manual curation effort**, given four PDFs with hundreds of pages and an existing page/chunk cache. It is not supported by the current 30 labels alone. OCR-only page text, two known evidence-label mismatches, repeated use of a few chunks, and the absence of documented negative-search scope make automatic question expansion unsafe. A practical target inside the requested range is 90 answerable, 25 unanswerable, and 10–15 ambiguous/clarification items (125–130 total), but keep the target flexible: ship only questions whose evidence/reason has been reviewed.

### Backward-compatible v3 schema proposal

Create a new versioned JSONL file only after the schema validator and review process are agreed. Keep current v2 field names so retrieval scripts can adapt the new records without rewriting old ground truth:

- Required: `id`, `category`, `question`, `answerable`, `expected_answer`, `expected_evidence`.
- Each answerable evidence item: exact `source_filename`, positive `physical_page`, optional integer `chunk_index`, evidence snippet, and a concise `support_explanation`.
- Add `question_class`: `answerable`, `unanswerable`, or `ambiguous`; `expected_behavior`: `answer`, `abstain`, or `clarify`; and `answerability_reason` for negatives/ambiguous cases. Keep `answerable` as the compatibility boolean (`true` only for answerable; false for other classes); new metrics must use `question_class` to keep ambiguity separate from corpus absence.
- Add a review record or companion manifest containing `verification_status`, verification method (source page image plus normalized extracted/indexed text), and any OCR uncertainty. Do not put reviewer personal details in public artifacts.
- For multi-evidence items, keep each source/page/chunk as a separate evidence entry and score both “any evidence retrieved” and “all required evidence retrieved.”

### Validation before admitting a row

The proposed deterministic validator should check:

1. Valid JSONL; stable unique IDs; required strings; valid class/behavior values; correct nonempty/empty answer and evidence rules.
2. Source filename belongs to the four-PDF corpus; physical page is within that PDF; chunk index, if given, is a nonnegative integer.
3. Nonempty evidence text normalizes to an exact substring of the specified source page/chunk. A human visually confirms its meaning against the original PDF, especially on OCR pages.
4. An unanswerable record has a precise missing fact and a documented search over all four PDFs (not only the expected source or a keyword-only scan). Ambiguous records state what clarification resolves them and are scored separately from negatives.
5. Exact and near-duplicate question checks; repeated evidence groups are marked and kept within one data split.
6. Multi-page/multi-passage records enumerate every required source span and state whether all spans are necessary.

Validation can establish record structure and text alignment, but not semantic correctness; human source review remains mandatory.

## 6. Recommended evaluation methodology

Report separate strata for source PDF, question category, answerability class, and evidence count.

- **Retrieval:** fresh query embeddings and live Qdrant reads under a pinned config; report Recall@k/MRR over answerable items, plus all-evidence completeness@k for multi-evidence items. Report top-score distributions and rejection rates for unanswerable questions separately. Keep historical saved-candidate runs labeled historical.
- **Context selection:** record each retrieved rank and each selected context reference. Measure relevant evidence context coverage/completeness and the rate at which a relevant retrieved passage is skipped by the character/token budget. This is separate from retrieval Recall.
- **Generation:** call the actual `/chat` endpoint with a fixed question order and one request at a time; save the request config, model endpoint/name, exact evidence/context references returned, raw generated/final answer, citations, abstention metadata, HTTP status and latency per question. Do not infer correctness from citation format.
- **Answer review:** human reviewers compare every factual claim with the source evidence and label correctness, completeness, support, correct/incorrect abstention, and citation source/page accuracy. Keep semantic correctness separate from retrieval/citation metrics; do not use an LLM judge as the only score.
- **Ambiguity:** score whether the system asks for the expected clarification, not as an unanswerable retrieval negative.
- **Reproducibility:** hash dataset and config; save fresh raw result JSON before calculating the Markdown report. Retain failures and timeouts as records; never silently drop them from denominators.
- **Leakage:** assign grouped passages/pages to splits; paraphrases sharing a chunk belong to the same split. Because the corpus is small and document-specific, document the split strategy and treat scores as corpus evaluation, not general Nepali capability.

## 7. Confirmed, uncertain, and not measured

| Status | Findings |
|---|---|
| **Verified from saved artifacts/code** | 30-item v2 dataset has 24 answerable / 6 unanswerable; fresh retrieval script/settings and metrics; metadata match definition; 23/25 evidence snippet matches; Phase 5 had one 504 and 11 unrun; all four PDFs exist; tests are predominantly fixture/mocked for generation. |
| **Verified in preceding live-host smoke, but not saved as evaluation artifacts** | API, Qdrant and local llama.cpp connected; default 800-char app prompt format could exceed the 1,024-token limit; at a temporary 650-char cap, Shak author and Champa mirror requests returned abstentions with recorded source references showing the evidence/context failures described above. |
| **Uncertain** | Root cause of the old 120-second server timeout; exact raw model output before support validation on recent abstentions; whether the absent Phase 6 report exists outside this checkout; whether all 100–150 proposed labels can meet source-review criteria without lowering quality. |
| **Not measured in this audit** | New retrieval/generation metrics, current Qdrant state changes, new model calls, new source-page OCR inspection, automatic semantic correctness, or full-corpus negative evidence. |

## 8. Recommended next phase

**Checkpoint 13, Phase 2: Recover the missing Phase 6 evidence and implement a read-only dataset validator, then curate a reviewed v3 pilot.** First obtain the 10/2 live RAG raw results/report or relabel those metrics as unreproducible. Then implement only an offline validator (no production changes) for IDs, classes, answers, source/page/chunk/snippet integrity, negative reasons, ambiguity behavior, and duplicate/shared-evidence warnings. Use it to prepare a small reviewed batch from the existing PDFs; keep v2 and all historical results unchanged. Expand to 100–150 only as verified evidence allows.

## Files created

- `evals/reports/archive/checkpoint13_phase1_baseline_report.md` — this audit and dataset-design report.

No dataset, evaluator, test, production code, or source file was modified. No model calls, Qdrant writes/deletes, re-indexing, dependency installation, commit, or push were performed during this audit.
