# Live Generation Sample

## Objective and conditions

This report summarizes a limited live FastAPI `/chat` sample captured after the local llama.cpp runtime was recovered. It tests whether answers can be generated with citations from selected retrieved context. It is not a full benchmark, and the 112-item v3 benchmark was not run. The raw sample is [`../../results/generation/generation_results.json`](../../results/generation/generation_results.json); the intended benchmark dataset is [`../../datasets/rag_benchmark_v3.jsonl`](../../datasets/rag_benchmark_v3.jsonl), with SHA-256 `df46f045592c834a5486cec9ceefcae6fb02eb7f6294c7c6503a813366b9d7ff`.

The sample used NepaliGPT-2.0 Q4_K_M via the local llama.cpp OpenAI-compatible endpoint. The recovery launcher was observed with context 2,048 and one slot. NepRAG’s recorded request configuration remained top-K 10, cutoff 0.25, lexical rerank 0.20, up to 64 output tokens, and a 120-second timeout. Calls were sequential.

## Results

The recovery report records 14 `/chat` calls, all HTTP 200, with no timeouts. Latency was 4.178–33.924 s (mean 20.274 s, median 21.773 s). Four responses carried answer citations; three answers matched expected answer and source/page/chunk. One `champa-author` smoke was partial: it returned the surname with a citation to Champa p.4/c.4 rather than the visually verified expected p.1/c.0 evidence.

The raw JSON contains 13 test rows. Twelve IDs are present in the current v3 dataset: three returned fully supported answers and nine abstained. One additional row, `champa-mirror-paraphrase`, is not in v3 and abstained. The separate `champa-author` smoke was partial. Therefore the report’s 14-call summary comprises 12 current v3 sample cases, one stale paraphrase case, and one separate smoke; it is not a 14-item v3 score.

Five additional direct llama.cpp requests returned HTTP 200 with 12 generated tokens each (1.295–1.728 s). Those short completions only verified inference/HTTP repeatability; they are not Nepali RAG quality results and several were intentionally cut off.

## What this demonstrates

The local model/API path completed sequential calls after runtime changes, and three sampled answerable questions produced expected answers with citations pointing to the expected source, physical page, and chunk. The same trace also shows safe abstentions where selected context did not support the expected answer and one partial answer citing a non-ground-truth page.

## Limitations

This is a selected, small sample, not a random sample and not the full frozen v3 suite. It contains a row removed from v3, plus a separate smoke question. No aggregate accuracy rate is claimed. The saved generation rows and recovery report should be reviewed together; no unrun v3 item is treated as a failure or success. Context support and retrieval quality were not uniformly successful. The copied raw JSON’s dataset path is normalized to this directory’s relative path; its answer/citation values are retained.
