# NepRAG Evaluation Suite

Evaluation data, reports, and raw results are stored separately. Historical runs remain archived; each report describes its own model, collection, dataset, and settings. Retrieval recall is not answer accuracy.

## Layout

```text
evals/
├── datasets/                 # reviewed inputs and datasets/archive/
├── results/                  # machine-readable outputs and results/archive/
├── reports/                  # human-readable reports and reports/archive/
└── scripts/                  # evaluation runners and dataset validator
```

The archive retains the original checkpoint filenames and measurements. Archived JSON/JSONL files were not rewritten. Reports may have path references updated to match this directory layout; their experiment values and conclusions are unchanged.

## Results at a glance

| Run | Dataset and configuration | Observed result | Limits |
|---|---|---|---|
| Checkpoint 9B fresh retrieval | 30 v2 questions; historical four-book, 1,107-point collection; CUDA; top 10; cutoff 0.25; lexical rerank 0.20 | Recall@1 0.542; Recall@3/5/10 0.625; MRR@10 0.569 | Historical baseline, not the current three-book corpus. [Checkpoint report](reports/archive/checkpoint9b_live_retrieval_report.md), [checkpoint raw results](results/archive/checkpoint9b_live_retrieval_results.json); see also the separately retained categorized snapshot [report](reports/retrieval/retrieval_report.md), [results](results/retrieval/retrieval_results.json). |
| Phase 3 integrated retrieval/context | 73 questions; three-book, 950-point snapshot; CPU in this run; dense + BM25, RRF, clause retrieval | Recall@10 0.736 overall; all labeled evidence reached context for 0.434 of answerable questions | 18/20 unanswerable questions still got some context. [Report](reports/phase3_completion_report.md), [per-question results](results/retrieval/phase3_hybrid_pipeline_results.json). |
| Gemma answer sample | Selected live `/chat` questions through local Ollama | Three current v3 cases returned supported answers; nine abstained | Small diagnostic sample, not the full benchmark. [Report](reports/generation/generation_report.md), [raw results](results/generation/generation_results.json). |
| Earlier end-to-end attempt | One of 12 selected requests | HTTP 504 after 120.281 seconds; remaining questions were not run | Failed historical attempt, retained separately from later runs. [Report](reports/end_to_end/rag_report.md), [raw result](results/end_to_end/timeout_results.json). |
| v3 benchmark | 112 reviewed cases: 80 answerable, 20 unanswerable, 12 ambiguous | Not run end to end | Dataset only; do not infer model performance from labels. [Dataset](datasets/rag_benchmark_v3.jsonl). |

The 30-question historical dataset is [`datasets/retrieval_questions_v2.jsonl`](datasets/retrieval_questions_v2.jsonl), SHA-256 `4201490f947d081ed28b2a01c74fd9ecf46d5aca28509cdf0c2662809a5ffc61`. The larger benchmark is [`datasets/rag_benchmark_v3.jsonl`](datasets/rag_benchmark_v3.jsonl), SHA-256 `df46f045592c834a5486cec9ceefcae6fb02eb7f6294c7c6503a813366b9d7ff`.

The v3 set is a manually assembled convenience sample, not a statistically representative sample. Some questions share evidence pages. Its validator checks structure and source/page bounds, not answer truth or the semantic validity of unanswerable labels.

## Method notes

The Checkpoint 9B retrieval report matches evidence by source filename and physical page, plus chunk index when labeled. Recall@k counts a hit if any labeled evidence matches in the top k; it does not measure complete multi-passage coverage. Its collection, date, model, device, and settings are in the report and raw JSON.

Phase 3 evaluates integrated retrieval and context separately from generation. It uses dense and BM25 candidates with reciprocal-rank fusion and evaluates whether all labeled evidence survives context selection. Results are limited to the three-book Qdrant snapshot and reviewed 73-question dataset.

The generation artifacts are saved live `/chat` traces. They include historical llama.cpp/NepaliGPT runs as well as current Ollama/Gemma samples. Do not combine their scores or describe the old model/runtime as current. The 112-item v3 benchmark has not been run end to end.

## Reproduction

From the repository root, validate the current datasets (requires source PDFs under `data/raw/`):

```bash
python evals/scripts/validate_dataset.py --pdf-dir data/raw \
  evals/datasets/retrieval_questions_v2.jsonl \
  evals/datasets/rag_benchmark_v3.jsonl
```

The fresh Checkpoint 9B retrieval runner reads the local Qdrant collection and creates new query embeddings; it does not write Qdrant. It writes to a new, named result/report path so it does not overwrite retained baselines:

```bash
python evals/scripts/evaluate_checkpoint9b_live.py
```

The 73-question Phase 3 runners are `evals/scripts/evaluate_retrieval_phase2.py` and `evals/scripts/evaluate_phase3_hybrid_pipeline.py`. Use a read-only Qdrant snapshot when the live application owns the local Qdrant storage lock. These runs consume local model and CPU/GPU resources and may write their configured evaluation outputs.

The older `evals/scripts/evaluate_retrieval.py` is a dense/context baseline and reads its dataset from `datasets/archive/`. It is a different experiment from the Checkpoint 9B fresh retrieval runner. The small API QA fixture is `datasets/nepali_qa.jsonl`; it has no retained score report.

Evaluation scripts preserve their experiment names and use unique output paths. Do not overwrite archived files when rerunning an experiment; specify a new output path for a new configuration or dataset version.
