# Retrieval Quality

## Objective and conditions

This evaluation measures whether production-style retrieval returns labeled source passages. It does not evaluate answer correctness. The fresh run was recorded on 2026-12-08 against `neprag_chunks_nepali_v1` (1,107 points, 768 dimensions), using `premmm/nepali-embedder-v1` on `cuda:0`, top-K 10, cosine cutoff 0.25, and lexical rerank weight 0.20. The exact dataset is [`../../datasets/retrieval_questions_v2.jsonl`](../../datasets/retrieval_questions_v2.jsonl), 30 questions (24 answerable, 6 unanswerable; SHA-256 `4201490f947d081ed28b2a01c74fd9ecf46d5aca28509cdf0c2662809a5ffc61`). The per-question run and environment metadata are in [`../../results/retrieval/retrieval_results.json`](../../results/retrieval/retrieval_results.json).

The runner embeds each query, retrieves dense top-10 candidates, applies the score cutoff and OCR correction overlay, then applies lexical reranking. A relevance hit is an exact source filename and physical page match, plus exact chunk index where supplied. A question counts as recalled if any expected evidence record matches; MRR uses the first matching rank. The six unanswerable questions are reported separately.

## Results

| Answerable questions (n=24) | Score |
|---|---:|
| Recall@1 | 0.542 |
| Recall@3 | 0.625 |
| Recall@5 | 0.625 |
| Recall@10 | 0.625 |
| MRR@10 | 0.569 |

Across all 30 queries, median end-to-end retrieval latency was 0.0109 s (mean 0.0110 s). Median query embedding was 0.0067 s and median Qdrant query was 0.0028 s. These are measurements from that local run and hardware, not general latency guarantees.

By source, Recall@10 was 0.667 for Shakuntala (n=6), 0.714 for Champa (n=7), 0.600 for Ananda Sataka (n=5), and 0.500 for Prithviraj Chauhan (n=6).

Three of six unanswerable queries were fully rejected by the 0.25 cutoff. The other three returned passages manually assessed as irrelevant to the requested fact. Thus the cutoff did not reliably identify all unanswerable questions.

## Interpretation and limitations

This is the strongest retained retrieval result because it is a fresh run of the production-style path with query embeddings and Qdrant candidates, not an offline rerun over saved candidates. Its overall metrics match the older post-reranking figures, but the run does not isolate a causal improvement from OCR migration or reranking.

The separate evidence-text audit found 23/25 snippets in their labeled indexed chunks; two Shakuntala evidence labels did not match the stored text. The relevance metric itself uses metadata, not snippet text, so this mismatch can overstate exact evidence coverage. The set is small and contains reused passages. Recall’s “any expected evidence” rule can also count a multi-passage query after retrieving only one required passage.

The raw JSON’s dataset path has been updated to the consolidated relative path; its dataset SHA-256 and result measurements are unchanged. Reproduction requires the recorded dataset, collection snapshot, embedding model and runtime. The collection and model weights are not included here.
