# Checkpoint 13 — Phase 3 Dataset Report

## Status: benchmark created; answerable coverage below target

Created `evals/datasets/archive/retrieval_quality_v3.jsonl` with 112 questions, within the 100–150 total target. Counts are 80 answerable, 20 unanswerable and 12 ambiguous. The answerable group is below the requested approximate 90–100. The benchmark is source reviewed and frozen; no low-confidence questions were added merely to reach a class quota.

The file's SHA-256 is `df46f045592c834a5486cec9ceefcae6fb02eb7f6294c7c6503a813366b9d7ff`.

## Distribution and review

Answerable primary source: Champa 23, Shakuntala 15, Ananda Sataka 25, Prithviraj Chauhan 17. All four PDFs are represented; source counts are 19–31% of positive questions. Categories include direct factual, conceptual, character, event, relationship/plot, poetry detail, Nepali word-form, spelling variation, multi-section evidence, title/author/metadata, unanswerable and ambiguous/clarification.

The pre-existing pilot (40 records, 29/11 answerable/unanswerable) and v2 (30, 24/6) are unchanged. The final v3 starts from the pilot and removes one superficial Champa mirror-song paraphrase, then adds questions only when a page image could be checked. All answerable v3 evidence has a physical page, source PDF, source snippet, visual-verification status and rationale. New chunk indices are omitted unless already known from a reliable existing record. Multi-page evidence is separately listed.

The v2 evidence pages were reviewed in the earlier Checkpoint 8 image audit; newly added answerable evidence was manually checked against original rendered pages in this continuation, including a second review of Shakuntala p.89 for the shared evidence warning. OCR/cache aided page location but was not used as final authority. Negative reasons are scoped to the four source texts. Ambiguous records intentionally have a missing referent and expected behavior `clarify`.

## Validation

Commands run against v2, pilot and v3 with `--pdf-dir data/raw`:

- v2: 30 rows, zero hard errors, 42 compatibility/reused-evidence warnings.
- pilot: 40 rows, zero hard errors, six reused-evidence warnings.
- final v3: 112 rows, zero hard errors, five reused-evidence warnings.

All source PDFs were opened read-only to obtain page counts; page bounds passed. There are no duplicate IDs and the validator emitted no exact/near-duplicate question warnings. The five shared-evidence warnings were manually reviewed and are documented in `checkpoint13_benchmark_completion_report.md`; one superficial duplicate pair present in the pilot was reduced to one row in v3 without editing the pilot.

## Limits

The desired answerable count was not reached: 80 rather than approximately 90–100. The dataset is a convenience sample of visually checked passages, not a statistically representative sample of each book. The 12 clarification cases are intentionally underspecified; they should be separately scored from factual answerability. The validator cannot establish semantic truth or prove exhaustive absence by itself.

See `evals/reports/archive/checkpoint13_benchmark_completion_report.md` for full category/source counts, shared-evidence decisions, SHA-256, and the curation rationale.
