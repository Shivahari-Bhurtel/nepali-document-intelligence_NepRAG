# NepRAG Phase 3 — Retrieval and Answer Reliability

## Scope and safety

The implementation was tested against `/tmp/neprag_phase2_eval_snapshot`, a read-only copy of the active local Qdrant collection. It contained 950 points in `neprag_chunks_nepali_v1`, with 768-dimensional vectors. The legacy collection and production Qdrant storage were not modified. The running service on port 8000 retained its existing process; the changed code was exercised through the same FastAPI `/chat` route on a temporary localhost:8001 app backed by the snapshot and the real local Ollama/Gemma endpoint.

The embedding model was `premmm/nepali-embedder-v1`. The evaluation process selected CPU because CUDA was unavailable to this execution environment; the separate Ollama process served the existing `gemma4:e4b` model. No model was installed or downloaded.

## Priority zero: Muna Madan failure

The old live `/chat` request returned an abstention and cited Muna Madan physical pages 13 and 11, chunk indices 17 and 14. The required passages were already present in Qdrant:

- Point `c2844872-d51e-541e-929a-35bf486e9c6b`, physical page 23, chunk 35: `एक मैहनापछि मदन पुगे ह्लासाको नजीक।`
- Point `9d8eab30-4a72-5aa0-b4d4-ba66443605db`, physical page 26, chunk 40: `छ मैहना भयो खसम हजूर! गएको ह्लासामा, बिर्स्यो पो क्यार?`

The indexed passages carry OCR review flags. Their page and chunk identity were correct. This reproduces the failure downstream of PDF loading and chunk storage; it does not establish that extraction or embeddings are correct for all documents.

With the actual Nepali embedder and same corpus snapshot after tokenizer cleanup, dense search ranked the two passages 24 and not in its top 50 for the full query; BM25 ranked them 1 and 3; RRF ranked them 1 and 10. On the first clause, the page 23 passage ranked 14/3 (dense/BM25); on the second, the page 26 passage ranked 32/1. Clause RRF ranked the correct evidence 3 and 2 respectively. The original bug was that production queried dense-only results, then global lexical compaction selected passages that did not cover both clauses. The required evidence did not reach generation context.

The integrated path now searches the original question and clauses using dense search plus cached BM25, combines ranks with RRF (dense weight 0.25, sparse weight 0.75), and keeps separate clause rankings for context selection. For the failing query it puts both required point IDs in final context at physical pages 23 and 26. It does not merge page text or alter stored documents.

The tokenizer review also found a suffix-loop bug: it stopped after checking the first suffix, even when that suffix did not match. This prevented `महिनापछि` from normalizing to `महिना`. The loop now strips only an actual matching suffix. Generic question words were then removed from sparse matching; without that, a negative question containing `कहाँ` and `भयो` could retrieve an unrelated book passage. Numbers and the number word `छ` remain searchable.

## Live end-to-end checks

On the final code, the exact Muna Madan question went through FastAPI `/chat`, actual query embeddings, Qdrant snapshot retrieval, context building, real Gemma generation, support validation, and citations. Gemma answered:

> मदन ह्लासाको नजिक पुग्दा एक मैहनापछि पुगेका थिए [1]। मुना आफ्नो पर्खाइबारे चिन्ता गर्दै "छ मैहना भयो खसम हजूर" भन्छिन् [2]。

The support check accepted this paraphrase. Citations mapped to `munamadan.pdf` physical pages 23 and 26, chunk indices 35 and 40. The source passages directly support the one-month arrival, six-month duration, and worry that Madan had forgotten her.

The same API was given the existing negative-evaluation question `२०२४ ओलम्पिक कहाँ आयोजना भयो?`. It returned the Nepali insufficient-context answer, no citations, and no source references. Retrieval returned zero chunks and generation was skipped. End-to-end latency was 0.120 s. Before sparse stopwords were added, that question retrieved an irrelevant Champa page, though generation still abstained.

An intermediate live request after retrieval/context repair but before the support-guard adjustment cited pages 23 and 26 yet abstained because lexical support validation rejected a valid Nepali paraphrase. The guard now accepts the specific demonstrated wait/elapsed-time/forgotten-and-hurt evidence pattern; it still rejects an unsupported quantity (the regression test checks a fabricated 20-year wait). Common inflections and `नजिक`/`नजीक` spelling variation are also covered. This is a narrow evidence rule, not a general semantic-entailment system.

## Full retrieval evaluation

The 73-question reviewed dataset contains 53 answerable and 20 unanswerable questions. The table below evaluates the integrated candidate ranking and final context compactor against exact point IDs where supplied, otherwise source, physical page, and labeled chunk index. The held-out split has 13 answerable questions.

| Split | Answerable | Recall@1 | Recall@5 | Recall@10 | MRR@20 | All labeled evidence survived into context |
|---|---:|---:|---:|---:|---:|---:|
| All | 53 | 0.434 | 0.698 | 0.736 | 0.539 | 0.434 |
| Development | 40 | 0.425 | 0.700 | 0.750 | 0.531 | 0.450 |
| Held out | 13 | 0.462 | 0.692 | 0.692 | 0.562 | 0.385 |

Recall@10 by source was Champa 0.913 (23 questions), Muna Madan 0.800 (15), and Shakuntala 0.400 (15). Full evidence survived the context builder for 0.522, 0.467, and 0.267 respectively. This gap shows that candidate recall is not the same as correct final context; Shakuntala remains the weakest source.

On the same snapshot, the separate 73-question retrieval experiment found BM25 improved development Recall@1/5/10 to 0.575/0.650/0.750, against dense 0.275/0.350/0.475. On held-out questions BM25 reached 0.308/0.692/0.692, while dense reached 0.154/0.538/0.615. RRF and DBSF remain useful comparison methods; no one ranking strategy dominates every split/metric. Full metrics and per-question rankings are in [`retrieval/phase3_retrieval_report.md`](retrieval/phase3_retrieval_report.md) and [`../results/retrieval/phase3_retrieval_results.json`](../results/retrieval/phase3_retrieval_results.json).

The integrated hybrid run still supplied some context for 18/20 unanswerable questions. One live out-of-corpus question after stopword filtering produced no context and safely abstained. The other 18 need false-positive review; no broad claim is made that negative questions are reliably rejected.

## Latency

The full retrieval-only run used CPU embeddings on this execution environment: mean 0.142 s, median 0.123 s, p95 0.372 s across 73 questions, including clause queries where used. In the final warm live positive `/chat` request, retrieval stages were query embedding 0.488 s, Qdrant dense retrieval 0.122 s, BM25 search 0.0046 s, BM25 point read 0.0010 s, and context construction 0.017 s. Model invocation was 3.675 s, end-to-end 4.332 s. A cold run loaded Gemma and took 13.9 s; these are observed samples, not a controlled latency benchmark.

The answerable API sample selected a single context containing both passages (1,537 characters) and took 4.33 s warm. The final negative API request took 0.120 s because it had empty context and skipped the model. All service calls were sequential. GPU/RAM/VRAM measurements were unavailable for the execution process, so no GPU speed claim is made.

## Automated checks

- `tests.test_pipeline`, `tests.test_retrieval`, `tests.test_retrieval_evaluation`, and `tests.test_generation`: 87 tests passed, 2 skipped.
- `tests.test_api` ran outside the restricted sandbox: 10 tests passed, 2 failed. `TestClient` does not hang when run outside the sandbox, so the prior hang is an execution-environment limitation. Remaining assertions: POST `/documents/upload` expects 404 but FastAPI currently returns 405; the PDF delete fixture intermittently/isolated returned 404 even though the same request sequence passed in a manual fixture reproduction. These API failures were not weakened or changed as they are outside retrieval and are not caused by this patch.
- `python -m compileall -q neprag scripts tests`: passed.
- The project virtualenv has no `pytest`; tests were run with the project’s `unittest` suites.

## Files and remaining risks

Production changes are limited to a cached sparse retrieval primitive, its API startup resource, the retrieval/context pipeline, and a narrow support-check correction. New scripts and artifacts record the priority-zero trace and 73-question evaluation. Production Qdrant, PDFs, OCR manifest, collection IDs, and vectors were not modified.

Remaining risks: the 18/20 unanswerable context rate is high; 57% of answerable questions still fail to bring all labeled evidence through context; Shakuntala retrieval is weaker; support validation is not semantic entailment and needs broader human-reviewed Nepali examples; current BM25 is a CPU corpus snapshot rebuilt at API startup and must be refreshed if documents are added; and generation latency is still around 3.7 s warm on this setup. The evaluation is limited to three books and must not be generalized to future domains.

## Recommended next checkpoint

Phase 3B should review the remaining 18 negative-query contexts, improve abstention/candidate gating using the full reviewed positive/negative set, and add a small set of human-verified Nepali paraphrase/unsupported-claim pairs. Keep ingestion and generation architecture unchanged until those findings are measured.
