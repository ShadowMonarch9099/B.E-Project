# Evaluation reports

Reports produced by `backend/eval` (plan §9), each with the exact command that produced it. Every table in a report is captioned with its split, its number of questions and that command.

**Read this first.** The questions of Sakshya-Bench were written and checked by AI models, and AI models rated the answers and judged extra pages. No person has verified them yet. Use the figures to compare systems with each other, not as Sakshya's accuracy in absolute terms. The settings were fixed on the train and dev splits (commit `f005b16`), and the test split was run once, plus once more with the finished app ([final-checks.md](final-checks.md)).

## Test split

| Report | Main finding | Command |
| --- | --- | --- |
| [test-collection.md](test-collection.md) | Whole collection, 79 answerable questions: always-hybrid 0.798 nDCG@10, rule router 0.794, trained router 0.789, translate 0.744, direct 0.732 | `python -m eval run --split test --scope collection` |
| [test-collection-gold-only.md](test-collection-gold-only.md) | The same run counted on the original gold pages only | same run, before `python -m eval judge pages` |
| [test-document.md](test-document.md) | Inside one chosen document the routes do not differ | `python -m eval run --split test` |
| [test-off-topic.md](test-off-topic.md) | The gate on questions asked of an unrelated document | `python -m eval run --split test --scope wrong-document` |
| [ocr-noise.md](ocr-noise.md) | Recall under synthetic OCR noise | `python -m eval noise --split test` |
| [evidence-checks.md](evidence-checks.md) | Which checks notice an altered fact, by language | `python -m eval claims run` |
| [answers.md](answers.md) | Answers of the full app: 76% and 79% of given answers fully correct, 0 of 37 invented | `python -m eval answers --split test --yes` |

## The finished app

| Report | Main finding |
| --- | --- |
| [final-checks.md](final-checks.md) | Five checks with fixed pass marks, everything on the laptop: uploads, the whole path, question language, right page (90.8%), refusals |

## Public sets and models

| Report | Main finding |
| --- | --- |
| [public-sets.md](public-sets.md) | IndicQA and MIRACL-Hindi; transliteration lifts romanized Marathi from 0.11 to 0.64 nDCG@10 |
| [local-models.md](local-models.md) | Four small models for answering on the laptop; Gemma 4 E4B is used because it refuses best |
| [speed.md](speed.md) | Time and memory on the team laptop |

## Earlier development checks

These are not findings.

| Report | What it is | Command |
| --- | --- | --- |
| `known-item-sanity.md` (+ `.risk_coverage.svg`) | 100 sentences copied from random pages of the 67 indexed documents; each must retrieve its own page. Copied sentences favour lexical matching, so retrieval numbers are optimistic, and there are no unanswerable queries, so abstention cannot be judged. The translate route was left out because the English shadow index was still being built. | `python -m eval known-item --n 100 --systems sakshya,route:direct,route:hybrid,base:dense,base:hybrid,abl:-reranker,abl:-ocr-aware,abl:-digits,abl:-gate` |
| `ocr-noise-sanity.md` | Known-item queries from native pages (48 that fit in the chunk cap, from whole documents) against those pages with synthetic OCR noise at 0–30% target character error rate (4–25% measured), re-indexed in memory. Long copied sentences keep enough intact text at every level, so only word BM25 drops (1.00 → 0.96 Recall@20); this shows the test works, not that OCR-aware weighting helps, which needs short real questions. | `python -m eval noise --queries known-item --n 60 --max-chunks 1200 --levels 0,0.05,0.1,0.2,0.3` |
| `vague-pilot.md` | 68 loosely asked questions (30 December 2026) before and after query understanding. **A development check, not a finding:** an AI assistant wrote the questions, checked the gold pages and built the feature, no person has verified them, and the feature was tuned on them. | `python -m eval vague --yes` |

The first two reports ran on the team laptop (Windows 11 on Snapdragon X Elite, x64 Python under emulation, 16 GB RAM) on 3–4 October 2026 (known-item at commit `7dd17c2`, the noise test at `f40402b` plus its cap fix from `faa1e9e`), **while the backend was translating the English shadow index in the background**, so the latencies are upper bounds.
