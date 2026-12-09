# Checkpoint 9B Phase 5 — Live RAG Validation

**Status: blocked after the first request; no answer-quality conclusions can be drawn.**

## Preflight

- Before chat, `/health` returned HTTP 200 with generation reported available, and `/documents` listed all four indexed PDFs.
- Active collection observed at 1,107 points / 768 dimensions; legacy collection at 153 points / 1,024 dimensions.
- `premmm/nepali-embedder-v1` loaded from the local cache on CUDA at preflight. Later `nvidia-smi` could not communicate with the NVIDIA driver.
- Configured generation endpoint: `http://127.0.0.1:9931/v1`; model: `nepaligpt-2.0-q4_k_m.gguf`.

## Live endpoint result

The first actual FastAPI `POST /chat` request used question `champa-grandfather`. The API returned HTTP 504 with `{"detail":"Answer generation timed out."}` after approximately 120.28 seconds. The API log recorded `GenerationTimeoutError` and a 120 second generation timeout. No answer, retrieved passages, or citations were returned to the caller.

After the timeout, both `127.0.0.1:8000` (FastAPI) and `127.0.0.1:9931` (llama.cpp) refused new connections; no `llama-server` process was visible. The NVIDIA management utility also reported that it could not communicate with the driver. Therefore, the remaining eleven requests were not sent.

## Selected questions and status

| ID | Question | Expected answer | Expected evidence | Live status |
|---|---|---|---|---|
| champa-grandfather | हजुरबुबाले खेल्न भनेपछि चम्पाले के गरिन्? | उफ्रँदै र नाच्दै बाहिर निस्किन् | champa_print.pdf p.10 (chunk 18) | HTTP 504 generation timeout |
| champa-wedding-night | विवाहको रात चम्पालाई निद्रा लाग्यो? | लागेन | champa_print.pdf p.24 (chunk 60) | not run (service unavailable) |
| champa-letter-time | चम्पाले रामकान्तको पत्र कति दिनपछि फेला पारिन्? | पाँचौँ दिनमा | champa_print.pdf p.45 (chunk 119) | not run (service unavailable) |
| shak-author | शाकुन्तल महाकाव्यका लेखक को हुन्? | लक्ष्मीप्रसाद देवकोटा | LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf p.2 (chunk 1) | not run (service unavailable) |
| shakuntala-dream-setting | शकुन्तला सपनामा कहाँ थिइन्? | वनमा परीसँग | LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf p.89 (chunk 158) | not run (service unavailable) |
| shak-gautami | गौतमिले शकुन्तलालाई के नगर्नु भनेकी छन्? | गिजिएर नबस्नु | LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf p.227 (chunk 417) | not run (service unavailable) |
| ananda-opening-image | आनन्द-शतकको पहिलो पदमा संसारले के लपेट्छ? | दुःख नाना | sahityaras-aananda-sataka.pdf p.1 (chunk 0) | not run (service unavailable) |
| ananda-multi-section | आनन्द-शतकले संसारको दुःख र शान्तिको चित्र कसरी प्रस्तुत गर्छ? | संसारलाई दुःखले बेरिएको र अँध्यारो सडकमा शान्तिको शीतल ज्वाला रहेको चित्र दिन्छ। | sahityaras-aananda-sataka.pdf p.1 (chunk 0); sahityaras-aananda-sataka.pdf p.15 (chunk 14) | not run (service unavailable) |
| prithviraj-title | पृथ्वीराज चौहान कविताको शीर्षक के हो? | पृथ्वीराज चौहान | sahityaras-prithviraj-chauhan.pdf p.1 (chunk 0) | not run (service unavailable) |
| prithviraj-addressee | पृथ्वीराज चौहान काव्यमा कविले कसलाई सम्बोधन गरेका छन्? | भाइ बहिनी | sahityaras-prithviraj-chauhan.pdf p.1 (chunk 0) | not run (service unavailable) |
| noanswer-champa-university | चम्पाले कुन विश्वविद्यालयबाट स्नातक गरेकी थिइन्? | unanswerable | — | not run (service unavailable) |
| external-2024-olympics | २०२४ ओलम्पिक कहाँ आयोजना भयो? | unanswerable | — | not run (service unavailable) |

The questions and expected evidence above come from `evals/datasets/archive/retrieval_quality_expanded_v2.jsonl`; no ground truth was invented. The full selected set and exact expected evidence are preserved in the companion JSON. No successful RAG outputs exist for this run.

## Metrics and answer review

- Answer success rate: **not computable** (0 answers returned).
- Citation accuracy: **not computable** (0 citations returned).
- Correct abstention rate: **not computable** (no responses returned).
- Latency for the failed first request: **120.281 seconds** from the API performance log. This is a failure latency, not successful end-to-end answer latency.
- Per-question correctness, support, citation mapping, and abstention: **not assessable**.

## Failure and scope

Observed failure: generation timed out at the configured 120 second limit; immediately afterward the llama.cpp server and FastAPI became unreachable, and the GPU driver could not be queried. The evidence does not establish why the server exited, so no root cause beyond the observed timeout and subsequent service/driver unavailability is claimed.

No production fix was made because the live generation service was unavailable and the failure could not be reproduced with the model. No tests were run. No Qdrant writes, deletes, re-ingestion, PDF/OCR-manifest edits, or model changes were performed. Existing uncommitted project changes were preserved.

## Artifacts

- `evals/results/archive/checkpoint9b_live_rag_results.json` — preflight observations, attempted request error, all 12 selected dataset questions and their run statuses.
- `evals/reports/archive/checkpoint9b_live_rag_report.md` — this report.

Live answer validation must be resumed only after FastAPI, llama.cpp, and CUDA are available again.
