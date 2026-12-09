# Checkpoint 9B — Live Retrieval Evaluation

Run timestamp: 2026-12-08T18:23:52.889149+05:45
Dataset: `evals/datasets/archive/retrieval_quality_expanded_v2.jsonl` (SHA-256 `4201490f947d081ed28b2a01c74fd9ecf46d5aca28509cdf0c2662809a5ffc61`)
Collection: `neprag_chunks_nepali_v1`; 1107 points / 768 dimensions
Embedding model: `premmm/nepali-embedder-v1` on `cuda:0`
Settings: top-k=10, minimum score=0.25, lexical rerank weight=0.2

## Fresh retrieval metrics

Answerable questions (n=24): Recall@1 0.542, Recall@3 0.625, Recall@5 0.625, Recall@10 0.625, MRR@10 0.569.
Latency for all 30 questions: median 0.0109s, mean 0.0110s; query embedding median 0.0067s and Qdrant median 0.0028s.

## Per-document metrics

| Source PDF | Questions | R@1 | R@3 | R@5 | R@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|---:|
| `LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf` | 6 | 0.333 | 0.667 | 0.667 | 0.667 | 0.444 |
| `champa_print.pdf` | 7 | 0.714 | 0.714 | 0.714 | 0.714 | 0.714 |
| `sahityaras-aananda-sataka.pdf` | 5 | 0.600 | 0.600 | 0.600 | 0.600 | 0.600 |
| `sahityaras-prithviraj-chauhan.pdf` | 6 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |

## Corrected OCR questions

Corrected-page subset (n=5): Recall@1 0.800, Recall@3 0.800, Recall@5 0.800, Recall@10 0.800, MRR@10 0.800.

| Question | Source / physical page | Dense rank | Final rank | Retrieved after reranking |
|---|---|---:|---:|---|
| `ananda-opening-image` | sahityaras-aananda-sataka.pdf p.1 | 1 | 1 | yes |
| `champa-wedding-night` | champa_print.pdf p.24 | 4 | 1 | yes |
| `champa-grandfather` | champa_print.pdf p.10 | 1 | 1 | yes |
| `shak-author` | LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf p.2 | — | — | no |
| `ananda-multi-section` | sahityaras-aananda-sataka.pdf p.1, sahityaras-aananda-sataka.pdf p.15 | 1 | 1 | yes |

## Unanswerable questions

The 6 labeled unanswerable questions had 3 fully rejected by the 0.25 score cutoff. Top raw similarity scores: mean 0.334, range 0.058–0.674.

| Question | Top raw score | Cutoff rejects all? | Retrieved result count |
|---|---:|---|---:|
| `external-2024-olympics` | 0.057940354084363 | yes | 0 |
| `noanswer-prime-minister` | 0.18987341430908264 | yes | 0 |
| `noanswer-olympics-en` | 0.10667133914284564 | yes | 0 |
| `noanswer-champa-university` | 0.6742499441026034 | no | 10 |
| `noanswer-shak-nobel` | 0.4279166795124679 | no | 10 |
| `noanswer-ananda-publication` | 0.5450264398727795 | no | 10 |

The dataset has no positive evidence labels for these questions, so their passages are not included in answerable relevance metrics.

Manual review of the three cutoff-passing cases found that their retained passages do not answer the question: Champa's passage mentions a teacher/master but no university degree; the Shakuntala passages contain no Nobel information; and the Ananda-Sataka poem plus unrelated Shakuntala imprint do not provide Ananda-Sataka's first publication year.

## Previous-result comparison

| Evaluation | R@1 | R@3 | R@5 | R@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| Checkpoint 7 dense before lexical reranking | 0.333 | 0.417 | 0.458 | 0.625 | 0.411 |
| Checkpoint 7 after lexical reranking | 0.542 | 0.625 | 0.625 | 0.625 | 0.569 |
| Checkpoint 9 offline saved-candidate evaluation | 0.542 | 0.625 | 0.625 | 0.625 | 0.569 |

## Ground-truth and interpretation notes

Relevance uses the existing evaluator rule: exact `source_filename` and physical page, plus exact `chunk_index` when labeled. Evidence text is audited separately after NFC normalization and whitespace folding. 23/25 evidence snippets matched their labeled chunks; 2 did not. These mismatches can make metadata-based recall overstate exact text coverage.

The previous Checkpoint 7 values are historical results, not fresh runs. Checkpoint 9 used saved candidate sets. Any difference here combines fresh query embeddings and candidate retrieval, the migrated OCR-corrected vectors, and this fixed production cutoff/reranker evaluation; it cannot isolate the causal effect of OCR correction.

Evidence-label snippet mismatches:

| Question | Source PDF | Physical page | Chunk index |
|---|---|---:|---:|
| `shak-friends` | `LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf` | 81 | 144 |
| `shak-palace` | `LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf` | 89 | 158 |

No generation model was called and Qdrant was read only.
