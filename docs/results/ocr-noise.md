# OCR-noise stress test

> Answerable Sakshya-Bench questions of the test split whose document is native.

- **Command:** `python -m eval noise --split test --questions bench/questions.jsonl`
- **Commit:** f005b16+uncommitted · 2026-12-31T01:26:50+00:00 · 49 questions, 1752 chunks

| Target CER | Measured CER | dense | word | char | hybrid | hybrid+ocr-aware |
| --- | --- | --- | --- | --- | --- | --- |
| 0% | 0.0% | 0.980 | 0.959 | 0.980 | 0.980 | 0.980 |
| 5% | 4.9% | 0.959 | 0.918 | 0.980 | 0.939 | 0.939 |
| 10% | 8.9% | 0.959 | 0.939 | 0.959 | 0.939 | 0.939 |
| 20% | 17.0% | 0.959 | 0.857 | 0.959 | 0.939 | 0.939 |
| 30% | 25.2% | 0.878 | 0.837 | 0.939 | 0.918 | 0.918 |

Recall@20 at page level, first stage only (no reranker), each question within its own document. OCR-aware weighting gives every chunk an OCR confidence of 1 - CER.
