# End-to-End RAG Attempt

## Objective and conditions

This record documents an earlier live `/chat` attempt through retrieval, context construction, and local generation. It is kept as operational evidence, not as an answer-quality score. The source is [`../../results/end_to_end/timeout_results.json`](../../results/end_to_end/timeout_results.json), using the 30-item v2 dataset at [`../../datasets/retrieval_questions_v2.jsonl`](../../datasets/retrieval_questions_v2.jsonl) (SHA-256 `4201490f947d081ed28b2a01c74fd9ecf46d5aca28509cdf0c2662809a5ffc61`). The application used the local NepaliGPT-2.0 Q4_K_M endpoint with a 120-second generation timeout.

## Result

One request, `champa-grandfather`, was sent. FastAPI returned HTTP 504 with `Answer generation timed out.` after 120.281 seconds. No answer, retrieval passages, or citations were returned to the caller. The API and llama.cpp endpoints subsequently refused connections; the remaining 11 selected questions were not run.

Answer accuracy, citation accuracy, correct abstention, and retrieval/context success for this request are **not measured**. The timeout establishes a failed end-to-end request; the saved trace does not establish why the model server stopped responding. Later calls completed after runtime recovery, but their sampled answer quality is documented separately in [`../generation/generation_report.md`](../generation/generation_report.md).

## Limitations

This is a single failed request followed by an aborted run, not a benchmark. Do not count unrun questions as incorrect answers. It is retained to make the earlier failure visible alongside later recovered-but-partial generation evidence.
