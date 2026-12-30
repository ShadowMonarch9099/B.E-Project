# Sakshya-Bench annotation guideline

Sakshya-Bench tests whether a system finds the right **page** of a public English, Hindi or Marathi document, and whether it stays silent when the documents hold no answer.

## Who made the questions

| Step | Done by | Recorded as |
| --- | --- | --- |
| Draft a question and quote its evidence | `openai/gpt-oss-120b`, one page at a time | `created_by`, `gold.annotator` |
| Find the page and evidence again, without seeing the draft's answer | a different model, `deepseek/deepseek-v4.1-flash` | `second.annotator` |
| Read the questions and drop bad ones | Claude (AI assistant) | status `ai_checked` |
| Verify | **a person: still to be done** | status `verified` |

No person has checked these questions yet. Agreement figures compare two models. Do not call them inter-annotator agreement between people, in the report or in a viva.

## What a person does

1. `python -m app.bench import --sample` loads the 15% sample into `/annotate` as drafts; without `--sample`, all of them.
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

## Known limits

- The questions come from single pages, so none needs two pages combined.
- Dropping questions that the second model could not place removes some hard but fair ones, so scores run high.
- `gpt-oss-120b` wrote the questions and also writes the app's hosted answers.
