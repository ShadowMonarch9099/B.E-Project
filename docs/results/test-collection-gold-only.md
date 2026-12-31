# Sakshya evaluation: test split

> 131 of 131 questions are AI-checked. These questions were written by a language model and checked by AI models, not by people. Read the numbers as a comparison of systems on one AI-made test set, not as human-verified accuracy.

- **Split:** test · **scope:** collection (79 documents in the collection)
- **Questions:** 94 (79 answerable, 15 unanswerable); skipped: {'makes sense only once a document is chosen': 37}
- **Command:** `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope collection --name collection`
- **Commit:** f005b16 · **date:** 2026-12-30T23:58:12+00:00 · **machine:** Windows-10-10.0.26300-SP0 (12 CPUs)
- **Config:** top-k 40, top-n 6, tau 0.15, RRF weights {'dense': 1.0, 'word': 1.0, 'char': 0.6, 'exact': 0.8, 'translate': 1.0}
- **Peak RAM of the evaluation process:** 5316.2 MB · run time 1046.0 s

## RQ1: retrieval by route (answerable questions, page level)

| System | Recall@5 | Recall@20 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- |
| Direct route, full stack | 0.722 [0.608, 0.810] | 0.759 [0.658, 0.848] | 0.606 [0.505, 0.699] | 0.643 [0.545, 0.733] |
| Translate route, full stack | 0.734 [0.639, 0.823] | 0.785 [0.696, 0.867] | 0.601 [0.503, 0.689] | 0.641 [0.548, 0.725] |
| Hybrid route, full stack | 0.823 [0.728, 0.899] | 0.854 [0.772, 0.924] | 0.702 [0.604, 0.784] | 0.735 [0.645, 0.809] |
| Sakshya (router, all components) | 0.810 [0.722, 0.892] | 0.861 [0.785, 0.930] | 0.676 [0.579, 0.758] | 0.713 [0.629, 0.789] |
| Oracle (best route per question; upper bound for routing) | 0.861 [0.785, 0.930] | 0.899 [0.835, 0.956] | 0.722 [0.629, 0.798] | 0.759 [0.678, 0.830] |

Mean with a 95% bootstrap interval. _test split · n = 79 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope collection --name collection`_

Best fixed route on this split (by MRR@10): **route:hybrid**.

### By question language (Recall@20 / MRR@10)

| System | en (n=27) | hi (n=22) | mr (n=30) |
| --- | --- | --- | --- |
| Direct route, full stack | 0.78 / 0.67 | 0.68 / 0.43 | 0.80 / 0.67 |
| Translate route, full stack | 0.76 / 0.63 | 0.82 / 0.48 | 0.78 / 0.66 |
| Hybrid route, full stack | 0.81 / 0.71 | 0.82 / 0.53 | 0.92 / 0.82 |
| Sakshya (router, all components) | 0.81 / 0.71 | 0.91 / 0.54 | 0.87 / 0.75 |

_test split · n = 79 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope collection --name collection`_

### By document type (Recall@20 / MRR@10)

| System | native (n=46) | scanned (n=33) |
| --- | --- | --- |
| Direct route, full stack | 0.83 / 0.66 | 0.67 / 0.53 |
| Translate route, full stack | 0.87 / 0.65 | 0.67 / 0.53 |
| Hybrid route, full stack | 0.89 / 0.72 | 0.80 / 0.68 |
| Sakshya (router, all components) | 0.93 / 0.71 | 0.76 / 0.63 |

_test split · n = 79 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope collection --name collection`_

### By slice (Recall@20 / MRR@10)

| System | cross_language (n=26) | romanized (n=14) | same_language (n=39) |
| --- | --- | --- | --- |
| Direct route, full stack | 0.60 / 0.38 | 0.75 / 0.61 | 0.87 / 0.75 |
| Translate route, full stack | 0.79 / 0.47 | 0.68 / 0.55 | 0.82 / 0.71 |
| Hybrid route, full stack | 0.73 / 0.54 | 0.89 / 0.70 | 0.92 / 0.81 |
| Sakshya (router, all components) | 0.83 / 0.54 | 0.89 / 0.70 | 0.87 / 0.76 |

_test split · n = 79 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope collection --name collection`_

### By question type (Recall@20 / MRR@10)

| System | date (n=13) | list (n=3) | numeric (n=26) | other (n=27) | person (n=6) | place (n=1) | procedure (n=3) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Direct route, full stack | 0.77 / 0.54 | 1.00 / 0.83 | 0.81 / 0.64 | 0.70 / 0.60 | 0.67 / 0.54 | 0.00 / 0.00 | 1.00 / 0.73 |
| Translate route, full stack | 0.77 / 0.55 | 1.00 / 0.83 | 0.83 / 0.63 | 0.69 / 0.55 | 1.00 / 0.73 | 0.00 / 0.00 | 1.00 / 0.73 |
| Hybrid route, full stack | 0.85 / 0.61 | 1.00 / 0.83 | 0.88 / 0.72 | 0.83 / 0.73 | 0.83 / 0.75 | 0.00 / 0.00 | 1.00 / 0.75 |
| Sakshya (router, all components) | 0.85 / 0.55 | 1.00 / 0.83 | 0.87 / 0.69 | 0.83 / 0.70 | 1.00 / 0.73 | 0.00 / 0.00 | 1.00 / 0.73 |

_test split · n = 79 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope collection --name collection`_

Routes the router chose: direct 6, hybrid 57, translate 31.

## Baselines (plan §9.2)

| System | Recall@20 | MRR@10 | Δ Recall@20 vs Sakshya | Δ MRR@10 vs Sakshya |
| --- | --- | --- | --- | --- |
| Vanilla dense: E5 only, no reranker, no gate | 0.709 [0.608, 0.810] | 0.499 [0.398, 0.601] | -0.152 [-0.247, -0.063] **real** | -0.177 [-0.268, -0.092] **real** |
| Translate-only: no reranker, no gate | 0.741 [0.646, 0.835] | 0.487 [0.389, 0.587] | -0.120 [-0.203, -0.051] **real** | -0.189 [-0.283, -0.103] **real** |
| Hybrid without reranking and without the gate | 0.829 [0.734, 0.899] | 0.580 [0.485, 0.675] | -0.032 [-0.101, +0.032] | -0.096 [-0.178, -0.013] **real** |

Δ is the paired bootstrap difference (1,000 resamples) with its 95% interval; **real** = the interval excludes zero. _test split · n = 79 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope collection --name collection`_

## Ablations (plan §9.3)

| System | Recall@20 | MRR@10 | Δ Recall@20 vs Sakshya | Δ MRR@10 vs Sakshya |
| --- | --- | --- | --- | --- |
| No transliteration view | 0.835 [0.753, 0.911] | 0.631 [0.533, 0.719] | -0.025 [-0.063, +0.000] | -0.045 [-0.091, -0.011] **real** |
| No digit normalization (question side) | 0.861 [0.785, 0.930] | 0.676 [0.579, 0.758] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| No OCR-aware weighting | 0.861 [0.785, 0.930] | 0.676 [0.579, 0.758] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| No reranker (fused order; the gate still scores the top 6) | 0.848 [0.772, 0.918] | 0.590 [0.494, 0.681] | -0.013 [-0.038, +0.000] | -0.086 [-0.153, -0.023] **real** |
| No evidence gate | 0.861 [0.785, 0.930] | 0.676 [0.579, 0.758] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

Δ is the paired bootstrap difference (1,000 resamples) with its 95% interval; **real** = the interval excludes zero. _test split · n = 79 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope collection --name collection`_

## Abstention and risk–coverage

Retrieval-level risk: answering counts as an error when the question is unanswerable or the gold page is not among the 6 passages sent to the answer model. Answer-level numbers need the answer model (`python -m eval answers`).

| System | Answered | Risk when answered | Abstention precision | Abstention recall | Wrongly abstained | AURC |
| --- | --- | --- | --- | --- | --- | --- |
| Sakshya (router, all components) | 0.94 | 0.28 | 0.50 | 0.20 | 3 | 0.182 |
| Sakshya with the trained router and calibrated gate | 0.81 | 0.26 | 0.28 | 0.33 | 13 | 0.190 |
| Direct route, full stack | 0.90 | 0.33 | 0.33 | 0.20 | 6 | 0.220 |
| Translate route, full stack | 0.91 | 0.33 | 0.38 | 0.20 | 5 | 0.203 |
| Hybrid route, full stack | 0.91 | 0.27 | 0.38 | 0.20 | 5 | 0.192 |
| Vanilla dense: E5 only, no reranker, no gate | 1.00 | 0.50 | – | 0.00 | 0 | 0.271 |
| Translate-only: no reranker, no gate | 1.00 | 0.50 | – | 0.00 | 0 | 0.290 |
| Hybrid without reranking and without the gate | 1.00 | 0.37 | – | 0.00 | 0 | 0.186 |
| No transliteration view | 0.88 | 0.28 | 0.45 | 0.33 | 6 | 0.190 |
| No digit normalization (question side) | 0.94 | 0.28 | 0.50 | 0.20 | 3 | 0.182 |
| No OCR-aware weighting | 0.94 | 0.28 | 0.50 | 0.20 | 3 | 0.182 |
| No reranker (fused order; the gate still scores the top 6) | 0.90 | 0.33 | 0.44 | 0.27 | 5 | 0.240 |
| No evidence gate | 1.00 | 0.30 | – | 0.00 | 0 | 0.182 |

_test split · n = 94 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope collection --name collection`_

![Risk–coverage curve](test-collection-gold-only.risk_coverage.svg)

## Latency per stage (sakshya, ms)

| Stage | p50 | p95 | n |
| --- | --- | --- | --- |
| dense | 18 | 30 | 94 |
| dense_en | 11 | 22 | 94 |
| embed | 91 | 185 | 94 |
| langid | 2 | 5 | 94 |
| lexical | 20 | 274 | 94 |
| probe | 501 | 1194 | 94 |
| rerank | 2635 | 5265 | 94 |
| retrieval_total | 3361 | 6801 | 94 |
| translate | 1195 | 2170 | 61 |
| transliterate | 530 | 1430 | 18 |

Measured on the first system run for each question, before any cache for it was warm. _test split · n = 94 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope collection --name collection`_
