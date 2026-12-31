# Sakshya-Bench v1

399 questions over 74 public English, Hindi and Marathi documents (Maharashtra government resolutions, collectorate notices, health-worker manuals, university circulars, gazettes, lecture notes, the Constitution of India). Each answerable question names the page that answers it and the exact words that prove it. 58 questions have no answer in the documents.

> **AI-written and AI-checked.** Language models wrote the questions and marked the evidence, a second model searched for the page again, and an AI assistant removed poor drafts. No person has verified them yet; 65 are marked `for_people` for that. Use the set to compare systems, and say this whenever you quote a number from it.

## Files

| File | What it holds |
| --- | --- |
| `questions.jsonl` | The questions, one per line |
| `manifest.json` | 79 documents: title, source URL, publisher, SHA-256, pages, language mix, scanned share, split. Five have no questions and only make the search harder |
| `pages_judged.jsonl` | For 4,336 question–page pairs: does this page also answer the question? Judged by an AI model over the pooled top five pages of every compared system |
| `claims.jsonl` | 339 pairs of a right answer sentence and the same sentence with one fact changed, to test evidence checks. Written by a model; the label `changed` says which kind of fact it was asked to change, and it did not always obey |
| `questions_facts.json` | How many drafts were written and dropped, and the agreement between the two models |

## A question

| Field | Meaning |
| --- | --- |
| `slice` | `same_language` (162), `cross_language` (120), `romanized` (59), `unanswerable` (58) |
| `lang`, `script` | Language of the question (`mr` 144, `en` 138, `hi` 117) and its script |
| `split` | `train` 205, `dev` 63, `test` 131; by document, frozen |
| `gold` | Page number (from 1), the evidence (`span`) and who marked it |
| `second` | The other model's page and evidence |
| `answer` | Reference answer |
| `needs_document` | 117 questions that make sense only once a document is chosen. Leave them out when searching the whole collection |
| `for_people` | The 65 questions a person should check first |

The two models agreed on the page for 86.4% of 419 pairs (Cohen's κ 0.86); token F1 of the evidence was 0.75.

## The documents are not included

The sources state no open licence, so the files are not redistributed. `python -m app.bench fetch` downloads them from the URLs in the manifest, and `python -m app.bench index` reads and indexes them. `fetch` compares each file with its SHA-256 and warns when the publisher has changed it; the gold pages of such a file may no longer match.

## Run it

```bash
cd backend
python -m eval run --split dev --questions bench/questions.jsonl --scope collection   # try things here
python -m eval run --split test --questions bench/questions.jsonl --scope collection  # once, at the end
```

How the questions were made, the rules for a good question and what was fixed before the test split was opened: [`docs/annotation_guideline.md`](../../docs/annotation_guideline.md). Results: [`docs/results`](../../docs/results/README.md).
