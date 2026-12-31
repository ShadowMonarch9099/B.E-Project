# Sakshya evaluation: test split

> 131 of 131 questions are AI-checked. These questions were written by a language model and checked by AI models, not by people. Read the numbers as a comparison of systems on one AI-made test set, not as human-verified accuracy. Pages that an AI judge found to answer the question as well (pooled from every system's top 5) count as right.

- **Split:** test · **scope:** collection (79 documents in the collection)
- **Questions:** 94 (79 answerable, 15 unanswerable); skipped: {'makes sense only once a document is chosen': 37}
- **Command:** `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope collection --name collection`
- **Commit:** f005b16 · **date:** 2026-12-30T23:58:12+00:00 · **machine:** Windows-10-10.0.26300-SP0 (12 CPUs)
- **Config:** top-k 40, top-n 6, tau 0.15, RRF weights {'dense': 1.0, 'word': 1.0, 'char': 0.6, 'exact': 0.8, 'translate': 1.0}
- **Peak RAM of the evaluation process:** 127.9 MB · run time 1046.0 s

## RQ1: retrieval by route (answerable questions, page level)

| System | Recall@5 | Recall@20 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- |
| Direct route, full stack | 0.707 [0.621, 0.788] | 0.767 [0.685, 0.840] | 0.786 [0.701, 0.869] | 0.732 [0.652, 0.804] |
| Translate route, full stack | 0.757 [0.679, 0.826] | 0.824 [0.752, 0.888] | 0.783 [0.705, 0.862] | 0.744 [0.673, 0.810] |
| Hybrid route, full stack | 0.789 [0.710, 0.857] | 0.836 [0.762, 0.898] | 0.853 [0.779, 0.918] | 0.798 [0.728, 0.858] |
| Sakshya (router, all components) | 0.791 [0.722, 0.856] | 0.848 [0.787, 0.908] | 0.852 [0.784, 0.916] | 0.794 [0.732, 0.854] |
| Oracle (best route per question; upper bound for routing) | 0.871 [0.815, 0.919] | 0.921 [0.877, 0.958] | 0.883 [0.826, 0.937] | 0.858 [0.808, 0.902] |

Mean with a 95% bootstrap interval. _test split · n = 79 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope collection --name collection`_

Best fixed route on this split (by MRR@10): **route:hybrid**.

### By question language (Recall@20 / MRR@10)

| System | en (n=27) | hi (n=22) | mr (n=30) |
| --- | --- | --- | --- |
| Direct route, full stack | 0.75 / 0.79 | 0.73 / 0.78 | 0.81 / 0.79 |
| Translate route, full stack | 0.85 / 0.75 | 0.83 / 0.82 | 0.80 / 0.79 |
| Hybrid route, full stack | 0.77 / 0.82 | 0.82 / 0.82 | 0.91 / 0.90 |
| Sakshya (router, all components) | 0.79 / 0.83 | 0.90 / 0.86 | 0.87 / 0.87 |

_test split · n = 79 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope collection --name collection`_

### By document type (Recall@20 / MRR@10)

| System | native (n=46) | scanned (n=33) |
| --- | --- | --- |
| Direct route, full stack | 0.82 / 0.85 | 0.69 / 0.70 |
| Translate route, full stack | 0.92 / 0.83 | 0.69 / 0.72 |
| Hybrid route, full stack | 0.85 / 0.87 | 0.81 / 0.82 |
| Sakshya (router, all components) | 0.90 / 0.89 | 0.78 / 0.80 |

_test split · n = 79 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope collection --name collection`_

### By slice (Recall@20 / MRR@10)

| System | cross_language (n=26) | romanized (n=14) | same_language (n=39) |
| --- | --- | --- | --- |
| Direct route, full stack | 0.64 / 0.65 | 0.77 / 0.75 | 0.85 / 0.89 |
| Translate route, full stack | 0.81 / 0.76 | 0.73 / 0.64 | 0.87 / 0.85 |
| Hybrid route, full stack | 0.74 / 0.75 | 0.83 / 0.81 | 0.90 / 0.94 |
| Sakshya (router, all components) | 0.84 / 0.79 | 0.83 / 0.81 | 0.86 / 0.91 |

_test split · n = 79 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope collection --name collection`_

### By question type (Recall@20 / MRR@10)

| System | date (n=13) | list (n=3) | numeric (n=26) | other (n=27) | person (n=6) | place (n=1) | procedure (n=3) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Direct route, full stack | 0.77 / 0.72 | 0.89 / 1.00 | 0.83 / 0.82 | 0.69 / 0.74 | 0.71 / 0.75 | 0.33 / 1.00 | 1.00 / 1.00 |
| Translate route, full stack | 0.81 / 0.75 | 0.89 / 1.00 | 0.86 / 0.79 | 0.74 / 0.68 | 1.00 / 1.00 | 0.67 / 1.00 | 1.00 / 1.00 |
| Hybrid route, full stack | 0.85 / 0.79 | 0.89 / 1.00 | 0.89 / 0.86 | 0.77 / 0.84 | 0.83 / 0.83 | 0.33 / 1.00 | 1.00 / 1.00 |
| Sakshya (router, all components) | 0.92 / 0.83 | 0.89 / 1.00 | 0.84 / 0.82 | 0.77 / 0.82 | 1.00 / 1.00 | 0.67 / 1.00 | 1.00 / 1.00 |

_test split · n = 79 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope collection --name collection`_

Routes the router chose: direct 6, hybrid 57, translate 31.

## Baselines (plan §9.2)

| System | Recall@20 | MRR@10 | Δ Recall@20 vs Sakshya | Δ MRR@10 vs Sakshya |
| --- | --- | --- | --- | --- |
| Vanilla dense: E5 only, no reranker, no gate | 0.741 [0.656, 0.819] | 0.676 [0.585, 0.764] | -0.107 [-0.184, -0.038] **real** | -0.177 [-0.264, -0.098] **real** |
| Translate-only: no reranker, no gate | 0.790 [0.713, 0.858] | 0.662 [0.575, 0.751] | -0.058 [-0.121, -0.000] **real** | -0.190 [-0.282, -0.104] **real** |
| Hybrid without reranking and without the gate | 0.796 [0.715, 0.866] | 0.729 [0.635, 0.814] | -0.052 [-0.117, +0.003] | -0.124 [-0.203, -0.051] **real** |

Δ is the paired bootstrap difference (1,000 resamples) with its 95% interval; **real** = the interval excludes zero. _test split · n = 79 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope collection --name collection`_

## Ablations (plan §9.3)

| System | Recall@20 | MRR@10 | Δ Recall@20 vs Sakshya | Δ MRR@10 vs Sakshya |
| --- | --- | --- | --- | --- |
| No transliteration view | 0.825 [0.762, 0.887] | 0.811 [0.738, 0.885] | -0.023 [-0.049, -0.004] **real** | -0.042 [-0.083, -0.009] **real** |
| No digit normalization (question side) | 0.848 [0.787, 0.908] | 0.852 [0.784, 0.916] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| No OCR-aware weighting | 0.848 [0.787, 0.908] | 0.852 [0.784, 0.916] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| No reranker (fused order; the gate still scores the top 6) | 0.828 [0.767, 0.888] | 0.771 [0.686, 0.854] | -0.020 [-0.042, -0.003] **real** | -0.081 [-0.151, -0.015] **real** |
| No evidence gate | 0.848 [0.787, 0.908] | 0.852 [0.784, 0.916] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

Δ is the paired bootstrap difference (1,000 resamples) with its 95% interval; **real** = the interval excludes zero. _test split · n = 79 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope collection --name collection`_

## Abstention and risk–coverage

Retrieval-level risk: answering counts as an error when the question is unanswerable or the gold page is not among the 6 passages sent to the answer model. Answer-level numbers need the answer model (`python -m eval answers`).

| System | Answered | Risk when answered | Abstention precision | Abstention recall | Wrongly abstained | AURC |
| --- | --- | --- | --- | --- | --- | --- |
| Sakshya (router, all components) | 0.94 | 0.19 | 0.50 | 0.20 | 3 | 0.121 |
| Sakshya with the trained router and calibrated gate | 0.81 | 0.16 | 0.28 | 0.33 | 13 | 0.102 |
| Direct route, full stack | 0.90 | 0.22 | 0.33 | 0.20 | 6 | 0.131 |
| Translate route, full stack | 0.91 | 0.20 | 0.38 | 0.20 | 5 | 0.126 |
| Hybrid route, full stack | 0.91 | 0.20 | 0.38 | 0.20 | 5 | 0.122 |
| Vanilla dense: E5 only, no reranker, no gate | 1.00 | 0.33 | – | 0.00 | 0 | 0.149 |
| Translate-only: no reranker, no gate | 1.00 | 0.35 | – | 0.00 | 0 | 0.151 |
| Hybrid without reranking and without the gate | 1.00 | 0.29 | – | 0.00 | 0 | 0.133 |
| No transliteration view | 0.88 | 0.17 | 0.45 | 0.33 | 6 | 0.121 |
| No digit normalization (question side) | 0.94 | 0.19 | 0.50 | 0.20 | 3 | 0.121 |
| No OCR-aware weighting | 0.94 | 0.19 | 0.50 | 0.20 | 3 | 0.121 |
| No reranker (fused order; the gate still scores the top 6) | 0.90 | 0.21 | 0.44 | 0.27 | 5 | 0.135 |
| No evidence gate | 1.00 | 0.21 | – | 0.00 | 0 | 0.121 |

_test split · n = 94 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope collection --name collection`_

![Risk–coverage curve](test-collection.risk_coverage.svg)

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
