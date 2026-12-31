# Sakshya evaluation: test split

> 131 of 131 questions are AI-checked. These questions were written by a language model and checked by AI models, not by people. Read the numbers as a comparison of systems on one AI-made test set, not as human-verified accuracy. Pages that an AI judge found to answer the question as well (pooled from every system's top 5) count as right.

- **Split:** test · **scope:** document (79 documents in the collection)
- **Questions:** 131 (109 answerable, 22 unanswerable)
- **Command:** `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope document --name document`
- **Commit:** f005b16 · **date:** 2026-12-31T00:15:49+00:00 · **machine:** Windows-10-10.0.26300-SP0 (12 CPUs)
- **Config:** top-k 40, top-n 6, tau 0.15, RRF weights {'dense': 1.0, 'word': 1.0, 'char': 0.6, 'exact': 0.8, 'translate': 1.0}
- **Peak RAM of the evaluation process:** 128.3 MB · run time 809.3 s

## RQ1: retrieval by route (answerable questions, page level)

| System | Recall@5 | Recall@20 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- |
| Direct route, full stack | 0.759 [0.699, 0.823] | 0.788 [0.735, 0.847] | 0.888 [0.835, 0.937] | 0.767 [0.718, 0.818] |
| Translate route, full stack | 0.747 [0.690, 0.809] | 0.781 [0.729, 0.838] | 0.890 [0.836, 0.939] | 0.757 [0.707, 0.807] |
| Hybrid route, full stack | 0.756 [0.697, 0.817] | 0.788 [0.735, 0.846] | 0.883 [0.829, 0.933] | 0.764 [0.713, 0.815] |
| Sakshya (router, all components) | 0.748 [0.691, 0.812] | 0.777 [0.724, 0.838] | 0.879 [0.823, 0.931] | 0.755 [0.703, 0.806] |
| Oracle (best route per question; upper bound for routing) | 0.764 [0.704, 0.825] | 0.797 [0.748, 0.855] | 0.899 [0.852, 0.944] | 0.776 [0.727, 0.826] |

Mean with a 95% bootstrap interval. _test split · n = 109 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope document --name document`_

Best fixed route on this split (by MRR@10): **route:translate**.

### By question language (Recall@20 / MRR@10)

| System | en (n=35) | hi (n=32) | mr (n=42) |
| --- | --- | --- | --- |
| Direct route, full stack | 0.79 / 0.92 | 0.79 / 0.88 | 0.79 / 0.87 |
| Translate route, full stack | 0.79 / 0.92 | 0.78 / 0.88 | 0.77 / 0.87 |
| Hybrid route, full stack | 0.79 / 0.92 | 0.78 / 0.84 | 0.80 / 0.89 |
| Sakshya (router, all components) | 0.79 / 0.92 | 0.77 / 0.85 | 0.77 / 0.87 |

_test split · n = 109 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope document --name document`_

### By document type (Recall@20 / MRR@10)

| System | native (n=49) | scanned (n=60) |
| --- | --- | --- |
| Direct route, full stack | 0.72 / 0.94 | 0.84 / 0.85 |
| Translate route, full stack | 0.72 / 0.94 | 0.83 / 0.85 |
| Hybrid route, full stack | 0.72 / 0.91 | 0.85 / 0.86 |
| Sakshya (router, all components) | 0.72 / 0.91 | 0.83 / 0.85 |

_test split · n = 109 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope document --name document`_

### By slice (Recall@20 / MRR@10)

| System | cross_language (n=37) | romanized (n=19) | same_language (n=53) |
| --- | --- | --- | --- |
| Direct route, full stack | 0.79 / 0.88 | 0.81 / 0.81 | 0.78 / 0.93 |
| Translate route, full stack | 0.78 / 0.88 | 0.78 / 0.81 | 0.78 / 0.93 |
| Hybrid route, full stack | 0.78 / 0.83 | 0.81 / 0.81 | 0.79 / 0.94 |
| Sakshya (router, all components) | 0.77 / 0.85 | 0.81 / 0.81 | 0.77 / 0.93 |

_test split · n = 109 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope document --name document`_

### By question type (Recall@20 / MRR@10)

| System | date (n=19) | list (n=3) | numeric (n=40) | other (n=32) | person (n=9) | place (n=3) | procedure (n=3) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Direct route, full stack | 0.83 / 0.85 | 0.67 / 1.00 | 0.83 / 0.84 | 0.71 / 0.90 | 0.89 / 1.00 | 0.78 / 1.00 | 0.57 / 1.00 |
| Translate route, full stack | 0.83 / 0.85 | 0.67 / 1.00 | 0.82 / 0.85 | 0.69 / 0.90 | 0.89 / 1.00 | 0.78 / 1.00 | 0.57 / 1.00 |
| Hybrid route, full stack | 0.83 / 0.85 | 0.67 / 1.00 | 0.84 / 0.86 | 0.71 / 0.90 | 0.89 / 1.00 | 0.67 / 0.67 | 0.57 / 1.00 |
| Sakshya (router, all components) | 0.83 / 0.85 | 0.67 / 1.00 | 0.81 / 0.84 | 0.71 / 0.90 | 0.89 / 1.00 | 0.67 / 0.67 | 0.57 / 1.00 |

_test split · n = 109 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope document --name document`_

Routes the router chose: direct 32, hybrid 66, translate 33.

## Baselines (plan §9.2)

| System | Recall@20 | MRR@10 | Δ Recall@20 vs Sakshya | Δ MRR@10 vs Sakshya |
| --- | --- | --- | --- | --- |
| Vanilla dense: E5 only, no reranker, no gate | 0.783 [0.733, 0.842] | 0.785 [0.722, 0.847] | +0.006 [-0.012, +0.031] | -0.094 [-0.149, -0.042] **real** |
| Translate-only: no reranker, no gate | 0.775 [0.721, 0.834] | 0.785 [0.711, 0.851] | -0.002 [-0.019, +0.015] | -0.095 [-0.156, -0.038] **real** |
| Hybrid without reranking and without the gate | 0.785 [0.732, 0.843] | 0.814 [0.755, 0.876] | +0.008 [-0.016, +0.035] | -0.065 [-0.120, -0.015] **real** |

Δ is the paired bootstrap difference (1,000 resamples) with its 95% interval; **real** = the interval excludes zero. _test split · n = 109 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope document --name document`_

## Ablations (plan §9.3)

| System | Recall@20 | MRR@10 | Δ Recall@20 vs Sakshya | Δ MRR@10 vs Sakshya |
| --- | --- | --- | --- | --- |
| No transliteration view | 0.777 [0.724, 0.838] | 0.865 [0.808, 0.920] | +0.000 [+0.000, +0.000] | -0.015 [-0.036, +0.000] |
| No digit normalization (question side) | 0.772 [0.719, 0.833] | 0.870 [0.807, 0.925] | -0.005 [-0.014, +0.000] | -0.009 [-0.028, +0.000] |
| No OCR-aware weighting | 0.777 [0.724, 0.838] | 0.879 [0.823, 0.931] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| No reranker (fused order; the gate still scores the top 6) | 0.781 [0.729, 0.840] | 0.854 [0.801, 0.909] | +0.004 [-0.010, +0.019] | -0.025 [-0.067, +0.020] |
| No evidence gate | 0.777 [0.724, 0.838] | 0.879 [0.823, 0.931] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

Δ is the paired bootstrap difference (1,000 resamples) with its 95% interval; **real** = the interval excludes zero. _test split · n = 109 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope document --name document`_

## Abstention and risk–coverage

Retrieval-level risk: answering counts as an error when the question is unanswerable or the gold page is not among the 6 passages sent to the answer model. Answer-level numbers need the answer model (`python -m eval answers`).

| System | Answered | Risk when answered | Abstention precision | Abstention recall | Wrongly abstained | AURC |
| --- | --- | --- | --- | --- | --- | --- |
| Sakshya (router, all components) | 0.90 | 0.17 | 0.54 | 0.32 | 6 | 0.110 |
| Sakshya with the trained router and calibrated gate | 0.84 | 0.15 | 0.38 | 0.36 | 13 | 0.105 |
| Direct route, full stack | 0.90 | 0.16 | 0.54 | 0.32 | 6 | 0.110 |
| Translate route, full stack | 0.90 | 0.15 | 0.54 | 0.32 | 6 | 0.108 |
| Hybrid route, full stack | 0.90 | 0.16 | 0.54 | 0.32 | 6 | 0.106 |
| Vanilla dense: E5 only, no reranker, no gate | 1.00 | 0.25 | – | 0.00 | 0 | 0.125 |
| Translate-only: no reranker, no gate | 1.00 | 0.24 | – | 0.00 | 0 | 0.129 |
| Hybrid without reranking and without the gate | 1.00 | 0.26 | – | 0.00 | 0 | 0.127 |
| No transliteration view | 0.89 | 0.18 | 0.50 | 0.32 | 7 | 0.117 |
| No digit normalization (question side) | 0.90 | 0.18 | 0.54 | 0.32 | 6 | 0.115 |
| No OCR-aware weighting | 0.90 | 0.17 | 0.54 | 0.32 | 6 | 0.110 |
| No reranker (fused order; the gate still scores the top 6) | 0.89 | 0.17 | 0.47 | 0.32 | 8 | 0.119 |
| No evidence gate | 1.00 | 0.21 | – | 0.00 | 0 | 0.110 |

_test split · n = 131 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope document --name document`_

![Risk–coverage curve](test-document.risk_coverage.svg)

## Latency per stage (sakshya, ms)

| Stage | p50 | p95 | n |
| --- | --- | --- | --- |
| dense | 12 | 28 | 131 |
| dense_en | 6 | 13 | 131 |
| embed | 83 | 153 | 131 |
| langid | 2 | 4 | 131 |
| lexical | 10 | 22 | 131 |
| probe | 400 | 863 | 131 |
| rerank | 1919 | 4452 | 131 |
| retrieval_total | 2569 | 5488 | 131 |
| translate | 1147 | 2240 | 85 |
| transliterate | 507 | 1436 | 22 |

Measured on the first system run for each question, before any cache for it was warm. _test split · n = 131 · `python -m eval run --split test --questions bench/questions.jsonl --systems all --scope document --name document`_
