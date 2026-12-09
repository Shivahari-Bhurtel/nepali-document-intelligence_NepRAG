# Checkpoint 13 — Benchmark Completion Report

## Dataset status

Created and froze `evals/datasets/archive/retrieval_quality_v3.jsonl` with 112 unique questions. It is within the requested 100–150 total range and has no validator hard errors. Its class balance is below the requested answerable target: 80 answerable, 20 unanswerable, and 12 ambiguous (the target was approximately 90–100 answerable plus 20–30 unanswerable). The unanswerable count is in range; the answerable shortfall is disclosed rather than filled with weak paraphrases or OCR-only labels.

SHA-256: `df46f045592c834a5486cec9ceefcae6fb02eb7f6294c7c6503a813366b9d7ff`

## Distribution

| Class | Count |
|---|---:|
| Answerable | 80 |
| Unanswerable | 20 |
| Ambiguous / clarification expected | 12 |
| Total | 112 |

Answerable primary-source counts (a multi-page question is counted once by its first evidence item):

| PDF | Answerable questions |
|---|---:|
| `champa_print.pdf` | 23 |
| `LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf` | 15 |
| `sahityaras-aananda-sataka.pdf` | 25 |
| `sahityaras-prithviraj-chauhan.pdf` | 17 |

Source coverage is balanced across the four works (19–31% per PDF). The short Ananda Sataka contains many individually numbered, visually separable stanzas, so it has more answerable items than Shakuntala despite its shorter length. This is question/evidence coverage, not a random sample of pages.

All-category counts: poetry-detail 32; character 15; direct-factual 11; metadata 12; ambiguous 11; unanswerable 8; event 7; conceptual 5; plot-event 3; character-location 2; authorship 2; title-identification 1; multi-section 1; Nepali word-form 1; spelling variation 1. One ambiguous-class item is categorized as metadata, hence category labels do not map one-to-one to answerability classes.

## Ground-truth review

The 24 answerable v2 records were carried forward from the Checkpoint 8 audit, which documents visual inspection of every labeled evidence page and source-faithful corrections. New answerable items were written from rendered original PDF page images in this continuation; each v3 evidence object records `verification: source_visual` and a rationale. Physical pages are 1-based PDF page numbers. New examples omit chunk IDs unless an existing deterministic chunk mapping was already recorded and reliable. The reviewed spelling-variation item asks with `कनौजकी` while the source image spells the name `कन्नौजकी`. A word-form example tests the question's natural plural/inflection against the source wording.

The 20 negative items include scoped reasons for why these four literary PDFs cannot establish the requested current, external, or adaptation facts. A read-only search of all 689 cached extracted page texts was used as an aid for selected terms; it is not exhaustive semantic proof. The 12 ambiguous items intentionally omit a referent (book, event, person, verse, or relationship) and expect clarification. They have no expected factual answer or evidence.

The existing pilot and v2 were not modified. The pilot has one superficial mirror-song paraphrase pair (`champa-mirror-song` / `champa-mirror-paraphrase`). The final v3 omits only `champa-mirror-paraphrase`; it keeps the pilot file unchanged. Five validator shared-chunk warnings remain:

1. Champa p.45/chunk119: the letter-discovery day and Ramakanta's disappearance are separate facts in one chunk.
2. Shakuntala p.89/chunk158: dream setting and the golden palace detail are distinct parts of the visually reviewed passage; original page p.89 was re-inspected in this phase.
3. Ananda p.1/chunk0: opening-image detail versus a synthesis question that also requires p.15.
4. Prithviraj p.1/chunk0: title, first sarga, addressee, and first-verse imagery are distinct facts from a short opening passage.
5. Ananda p.15/chunk14: the stanza's peace-flame detail versus the multi-section synthesis that also requires p.1.

These are correlated retrieval observations and must be grouped by passage/page for any train/dev/test split. The duplicate mirror paraphrase was excluded rather than retaining two nearly identical questions.

## Validation and integrity

- v2: 30 records; 0 hard errors, 42 compatibility/shared-evidence warnings.
- Original pilot: 40 records; 0 hard errors, 6 shared-evidence warnings.
- Frozen v3: 112 records; 0 hard errors, 5 shared-evidence warnings.
- All four PDF page counts were loaded with PyMuPDF for physical-page upper-bound validation.
- IDs are unique; no exact duplicate/near-duplicate warning was emitted for v3. Five shared-evidence warnings are explicit above.
- The multi-section item lists two required physical pages (Ananda p.1 and p.15).
- 24 legacy answerable records have chunk IDs. New records have no inferred IDs.
- Seven focused validator tests pass; see `tests/test_eval_dataset_validator.py`.

The v3 validator checks schema, page ranges, evidence shape, classes, behavior/reason consistency, and declared visual verification. It does not independently semantically verify the answer; visual source review remains the authority.

## Limitation

The total 112-item benchmark reaches the requested size but has 80 answerable items, below the desired 90–100 range. The remaining gap is 10–20 independently useful answerable examples. More source pages must be reviewed before adding them. Do not use this benchmark as if it had the desired answerable coverage; report the exact class denominators.
