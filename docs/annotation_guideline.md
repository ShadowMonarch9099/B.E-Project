# Sakshya-Bench annotation guideline

Sakshya-Bench tests whether a system finds the right **page** of a public English, Hindi or Marathi document, and whether it stays silent when the documents hold no answer.

## Who made the questions

| Step | Done by | Recorded as |
| --- | --- | --- |
| Draft a question and quote its evidence, one page at a time | `openai/gpt-oss-120b` (302 of 399), `nvidia/nemotron-3-ultra-550b` (97) | `created_by`, `gold.annotator` |
| Find the page and evidence again, without seeing the draft's answer (the 341 answerable questions) | a different model each time: `nvidia/nemotron-3.5-super-vl-120b` (296), `deepseek/deepseek-v4.1-flash` (28), `nvidia/nemotron-3-ultra-550b` (17) | `second.annotator` |
| Read the questions and drop bad ones | Claude (AI assistant) | status `ai_checked` |
| Verify | **a person: still to be done** | status `verified` |

The free model services ran out of quota part-way, which is why more than one model appears in a row.

No person has checked these questions yet; 65 are marked `for_people` for that check. Agreement figures compare two models. Do not call them inter-annotator agreement between people, in the report or in a viva.

## Checking the 65 set-aside questions

Double-click `check_questions.bat`. Each question appears beside its page, with the evidence marked yellow. Choose *Right as it is*, *Needs a correction* or *Remove question*; every choice is saved at once in `backend/bench/human_checks.jsonl`, with the name typed at the top (the repository is public, so initials are enough). It does not change `questions.jsonl`. On another laptop, run `python -m app.bench fetch` once first.

## Writing questions, and marking pages twice

1. `python -m app.bench import --sample` loads the 15% sample into `/annotate` as drafts (set `SAKSHYA_RESEARCH=on` for the backend and the frontend first, the page is off otherwise); without `--sample`, all of them.
2. For each question, open the page and decide using the rules below. Correct the page or span, verify it, or delete it.
3. The other team member then opens the second queue. The first annotation is hidden; do not discuss a question before both are done.
4. `python -m app.bench stats` reports the agreement between the two of you (Cohen's κ on the page, token-F1 on the span).

## Rules

- **One page.** The gold page is the one page that best answers the question. If two pages state the same fact, choose the fuller one.
- **Evidence.** The shortest passage that supports the answer by itself. Never mark a heading alone.
- **Makes sense alone.** Someone who has not seen the page must understand the question. "What is the amount given here?" fails.
- **Substance.** Amounts, dates, conditions, duties, steps, offices. Not page layout, signatures or bare file numbers.
- **No private persons.** Drop questions about a named private person's money, caste, health, address or phone number. Office-holders in their public role are fine.
- **Unanswerable** means the topic is close and *no* page answers it. If any page does, it is answerable: fix it.
- **Language.** Same-language, cross-language and romanized follow the question as typed. Do not correct spelling in romanized questions; people type like that.

## Slices

| Slice | Target | Meaning |
| --- | --- | --- |
| `same_language` | 40% | Question in the document's main language |
| `cross_language` | 30% | Question in another of the three languages |
| `romanized` | 15% | Hindi or Marathi typed in Roman letters |
| `unanswerable` | 15% | Close to the topic, not in the document |

## Splits

Splits are by document (about 50% train, 15% dev, 35% test) and frozen before anything is trained. A document that a feature was tuned on earlier (`tuned_on` in the manifest) never goes to test. The router is trained on train; the refusal threshold is chosen on dev; test is run once, for the report.

## Fixed before any result was seen

- **Main setting:** search over the whole collection. Searching inside one chosen document is reported second.
- **`needs_document`** marks 117 questions that only make sense once a document is chosen ("What is the last date to apply?"). They are left out of the whole-collection runs. They were marked before any system was run.
- **Also-right pages.** Several documents state the same fact, so a page other than the gold page can be right. An AI judge (`nemotron-3.5-super-vl-120b`) reads the top five pages of every compared system, pooled, without being told which system found them. Scores are given both ways: gold page only, and gold plus judged pages.
- **Test is run once**, after the router, thresholds and checks are fixed on train and dev.

**Chosen on train and dev, before the test split was opened (31 December 2026):**

- *Router:* the app uses the trained router. It was never worse than the rules on dev, but its gain in cross-validation is small (nDCG@10 0.835 against 0.824), so the test compares both.
- *Gate:* the app keeps the simple threshold (best reranker score at least 0.15). The first trained gate used the length of the question as a shortcut and let 10 of 12 off-topic questions through. After we removed that input and added train questions asked of the wrong document, it was no better than the threshold (AURC on dev 0.134 against 0.124; lower is better). The test reports both, with the trained gate at the threshold that keeps the dev risk under 10%.
- *Off-topic questions* are a separate test: each question is asked of a document of another kind (`--scope wrong-document`), without the `needs_document` ones.

## Known limits

- The judge of the pooled pages was also the second annotator for 296 questions, so the two are not independent.

- The questions come from single pages, so none needs two pages combined.
- Dropping questions that the second model could not place removes some hard but fair ones, so scores run high.
- `gpt-oss-120b` wrote most of the questions and also writes the app's hosted answers.
