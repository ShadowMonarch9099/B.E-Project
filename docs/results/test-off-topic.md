# Sakshya evaluation: test split

> 131 of 131 questions are AI-checked. These questions were written by a language model and checked by AI models, not by people. Read the numbers as a comparison of systems on one AI-made test set, not as human-verified accuracy.

- **Split:** test · **scope:** wrong-document (79 documents in the collection)
- **Questions:** 94 (0 answerable, 94 unanswerable)
- **Command:** `python -m eval run --split test --questions bench/questions.jsonl --systems sakshya,sakshya:learned --scope wrong-document --name offtopic`
- **Commit:** f005b16 · **date:** 2026-12-31T00:29:30+00:00 · **machine:** Windows-10-10.0.26300-SP0 (12 CPUs)
- **Config:** top-k 40, top-n 6, tau 0.15, RRF weights {'dense': 1.0, 'word': 1.0, 'char': 0.6, 'exact': 0.8, 'translate': 1.0}
- **Peak RAM of the evaluation process:** 5500.6 MB · run time 354.5 s

## RQ1: retrieval by route (answerable questions, page level)

| System | Recall@5 | Recall@20 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- |
| Sakshya (router, all components) | – | – | – | – |

Mean with a 95% bootstrap interval. _test split · n = 0 · `python -m eval run --split test --questions bench/questions.jsonl --systems sakshya,sakshya:learned --scope wrong-document --name offtopic`_

Routes the router chose: direct 10, hybrid 43, translate 41.

## Abstention and risk–coverage

Retrieval-level risk: answering counts as an error when the question is unanswerable or the gold page is not among the 6 passages sent to the answer model. Answer-level numbers need the answer model (`python -m eval answers`).

| System | Answered | Risk when answered | Abstention precision | Abstention recall | Wrongly abstained | AURC |
| --- | --- | --- | --- | --- | --- | --- |
| Sakshya (router, all components) | 0.30 | 1.00 | 1.00 | 0.70 | 0 | 1.000 |
| Sakshya with the trained router and calibrated gate | 0.29 | 1.00 | 1.00 | 0.71 | 0 | 1.000 |

_test split · n = 94 · `python -m eval run --split test --questions bench/questions.jsonl --systems sakshya,sakshya:learned --scope wrong-document --name offtopic`_

![Risk–coverage curve](test-off-topic.risk_coverage.svg)

## Latency per stage (sakshya, ms)

| Stage | p50 | p95 | n |
| --- | --- | --- | --- |
| dense | 13 | 29 | 94 |
| dense_en | 6 | 15 | 94 |
| embed | 91 | 170 | 94 |
| langid | 2 | 5 | 94 |
| lexical | 10 | 22 | 94 |
| probe | 437 | 909 | 94 |
| rerank | 1002 | 3636 | 94 |
| retrieval_total | 1690 | 5916 | 94 |
| translate | 1169 | 2329 | 61 |
| transliterate | 560 | 1307 | 18 |

Measured on the first system run for each question, before any cache for it was warm. _test split · n = 94 · `python -m eval run --split test --questions bench/questions.jsonl --systems sakshya,sakshya:learned --scope wrong-document --name offtopic`_
