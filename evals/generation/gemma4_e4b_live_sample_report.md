# Gemma 4 E4B Live RAG Smoke Sample

- Run time (UTC): `2026-12-09T09:36:52.850541+00:00`
- Endpoint: `http://127.0.0.1:8000/chat`
- Model/runtime: `gemma4:e4b` through Ollama / LangChain ChatOllama
- Dataset: `evals/datasets/retrieval_phase2.jsonl`
- Questions: 5 (4 answerable, 1 unanswerable)
- Latency: median `1.50s`, mean `1.25s`, range `0.05–1.95s`

This is a small live integration sample, not a model-quality score. The API response includes cited source metadata but not the rendered evidence text, so answer correctness and citation entailment require manual checking against the expected source passage.

In this artifact, “expected evidence retrieved” means the exact expected source filename, physical page, and chunk appeared in the API's context `source_references`. The API does not expose the raw pre-context candidate IDs, so this is a context-selection check rather than raw candidate Recall@K.

## Observed outcome

- The two short factual questions (Champa and Shakuntala) received direct answers citing the expected physical page and chunk.
- The Muna separation question cited the expected page 11/chunk 14. Gemma's paraphrase failed the lexical support guard, so the application returned a verbatim quote from the same passage. This is grounded but less natural than a clear explanation.
- The answerable multi-part Muna journey question failed: the expected passages were not selected into context, and the application abstained. This is an unresolved retrieval failure.
- The out-of-corpus Olympics question correctly received an uncited abstention.
- Expected evidence was retrieved for 3 of 4 answerable questions and cited for 3 of 4. The single unanswerable question abstained correctly.
- These five questions are a smoke sample; they do not establish general retrieval recall, answer accuracy, or citation precision.

## Runtime observation

- `ollama ps` reported `gemma4:e4b` at 100% GPU with a 4096-token context after the live run.
- `nvidia-smi` identified the RTX 3050 Laptop GPU (6144 MiB) and reported 5048 MiB used and 0% utilization at the time sampled, after generation had completed. This is a point-in-time reading, not a per-request peak measurement.
- Across the four answerable requests, API stage logs showed mean query-embedding time about `0.062s` (median `0.018s`), Qdrant retrieval about `0.048s` (median `0.043s`), context construction about `0.005s`, and local model invocation about `1.43s`. The model's reported generation-eval time averaged `1.08s`; prompt evaluation averaged `0.33s`.

## champa-grandfather

- Question: हजुरबुबाले खेल्न भनेपछि चम्पाले के गरिन्?
- Expected: उफ्रँदै र नाच्दै बाहिर निस्किन्
- Answer: बूढाले "खेल्न जाक" भनेपछि चम्पा उफ्रँदै, नाच्दै कोठाबाट बाहिर निस्किन् [1]।
- Citation(s): champa_print.pdf p.10 chunk 18
- Context source reference(s): champa_print.pdf p.10 chunk 18
- Expected evidence retrieved/cited: True/True
- Latency: 1.50s

## shakuntala-dream-setting

- Question: शकुन्तला सपनामा कहाँ थिइन्?
- Expected: वनमा परीसँग
- Answer: शकुन्तला सपनामा वनमा परीसँग थिइन् [1]।
- Citation(s): LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf p.89 chunk 158
- Context source reference(s): LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf p.89 chunk 158
- Expected evidence retrieved/cited: True/True
- Latency: 1.04s

## munamadan-muna-separation-fear

- Question: मदन भोट जान लाग्दा मुना उनलाई नछाडी जान किन अनुरोध गर्छिन्?
- Expected: उनी एक्लै पर्ने र विरहले मन पोल्ने डरले।
- Answer: “अकेली मलाई, ननिभ्ने गरी विरह जलाई,” [1]
- Citation(s): munamadan.pdf p.11 chunk 14
- Context source reference(s): munamadan.pdf p.11 chunk 14
- Expected evidence retrieved/cited: True/True
- Latency: 1.73s

## munamadan-journey-and-wait-multi

- Question: मदन हलासाको नजिक पुग्दा कति समय बितेको थियो, र मदन गएको कति महिनापछि मुना आफ्नो पर्खाइबारे चिन्ता गर्छिन्?
- Expected: मदन एक महिनापछि हलासाको नजिक पुगे; मुना छ महिनापछि आफू बिर्सिइन् कि भनेर चिन्तित भइन्।
- Answer: दिइएको सन्दर्भमा यसको उत्तर दिन पर्याप्त जानकारी छैन।
- Citation(s): none
- Context source reference(s): munamadan.pdf p.13 chunk 17, munamadan.pdf p.11 chunk 14
- Expected evidence retrieved/cited: False/False
- Latency: 1.95s

## external-2024-olympics

- Question: २०२४ ओलम्पिक कहाँ आयोजना भयो?
- Expected: abstain
- Answer: दिइएको सन्दर्भमा यसको उत्तर दिन पर्याप्त जानकारी छैन।
- Citation(s): none
- Context source reference(s): none
- Expected evidence retrieved/cited: False/False
- Latency: 0.05s

## Limitations

- This five-question sample is a diagnostic smoke test, not a representative benchmark.
- The API returns citation metadata but not the final rendered context text; the stored expected passages are ground-truth references, not claims about verbatim model context.
- Answer correctness and citation entailment require human review of each answer and its cited page.
