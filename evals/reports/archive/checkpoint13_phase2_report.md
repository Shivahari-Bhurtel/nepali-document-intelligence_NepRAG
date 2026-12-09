# Checkpoint 13 — Phase 2 Report

## Outcome

The historical-evidence search and validator are complete. A 40-question reviewed pilot was created at `evals/datasets/archive/retrieval_quality_v3_pilot.jsonl`. It contains 29 answerable and 11 unanswerable questions. It passed the v3 structural validator with zero errors and six warnings for deliberately reused evidence groups.

## Historical evidence recovery

Searched the repository, saved evaluation JSON/JSONL, reports, scripts and available Git history for Checkpoint 9B Phase 5/6 question-level records. No Phase 6 report/raw results/per-question evidence were found in this checkout or history search. The repository records the later figures (3/10 supported answerable, 7/10 answerable abstentions, 2/2 unanswerable abstentions) only as a Checkpoint 12/release-brief claim. They cannot be independently verified here.

The persisted Phase 5 artifact is a distinct failed run: the first question received HTTP 504 after 120.281 seconds and the remaining 11 were not run. It does not substantiate the later score or establish the server-side cause. The fresh Checkpoint 9B retrieval evaluation is independently available, but it is not a generation evaluation.

## Validator

Created `evals/scripts/validate_dataset.py`. It reads JSONL without changing it, accepts v2 and v3, checks JSON parsing, IDs, questions, categories, answerability/behavior consistency, answer/evidence requirements, source names, physical page bounds (when PDFs are available), optional chunk identifiers, v3 visual-verification rationales, negative reasons, multi-page evidence, exact duplicates, near duplicates and shared evidence. Hard errors are separate from warnings. v3 uses `question_class` (`answerable`, `unanswerable`, `ambiguous`), `expected_behavior` (`answer`, `abstain`, `clarify`) and `answerability_reason` for negative/ambiguous items. Existing v2 remains unchanged and receives compatibility warnings for absent v3 fields.

Created `tests/test_eval_dataset_validator.py` with temporary-file based tests. All 7 tests passed. The v2 input passed with 0 errors and 42 expected compatibility/reuse warnings. The pilot passed with 0 errors and 6 evidence-reuse warnings.

## Pilot review and distribution

The original Checkpoint 8 audit reports that 22 page images were visually inspected, including all evidence pages for the 24 answerable v2 questions. It also documents its sample limitation, two Shakuntala OCR/index text mismatches, and four OCR transcription corrections. The pilot carries those 24 records forward with the source-faithful v2 evidence and adds five facts inspected directly from rendered original pages in this phase: Champa physical pages 26, 32 (two independent details), and 42; and Prithviraj physical page 61. No new chunk IDs were inferred; those five items cite PDF/page/snippet only. Existing chunk IDs are retained only for the legacy labels where previously recorded.

| Class | Count |
|---|---:|
| Answerable | 29 |
| Unanswerable | 11 |
| Total | 40 |

Pilot SHA-256: `bb91f9a8f390a55e12f93bdc61603c371b89a4d3fde282180c27bc3503100e5a`.

Evidence-bearing items by source (multi-page evidence is counted once per evidence span): Champa 11, Shakuntala 6, Ananda Sataka 6, Prithviraj Chauhan 7. The five new negative examples state why four literary works cannot establish current weather/economic/political facts, a modern software release date, or national area. As a scoped check, all 689 cached page texts across the four PDFs were searched for `क्षेत्रफल`, `ChatGPT`, `मुद्रास्फीति`, `राष्ट्रपति`, `मौसम`, and `आज काठमाडौं`. The only hit was a generic poetic use of `मौसम` in Shakuntala p.276, not a current forecast; other terms had no hits. This term search is not an exhaustive semantic proof. Negative-item absence claims are scoped to this four-PDF corpus; they are not claims about the world.

Categories represented include direct facts, poetry details, character, plot/event, metadata, authorship/title, paraphrase, character location and a two-page multi-section question. No ambiguous clarification item is included in the pilot; it needs a deliberately reviewed ambiguity example.

## Limitations and files

The pilot is a valid seed, not the comprehensive benchmark. It inherits correlated legacy rows that share source chunks; validator warnings identify these groups. The two previously noted Shakuntala text mismatches need careful handling in later retrieval metrics. Visual review remains sampled, not a complete OCR audit.

Files created/updated in this phase: `evals/scripts/validate_dataset.py`, `tests/test_eval_dataset_validator.py`, `evals/datasets/archive/retrieval_quality_v3_pilot.jsonl`, and this report. The pre-existing Phase 1 report and all production/data artifacts were preserved. No Qdrant, source PDF, OCR manifest, or v2 write was made.
