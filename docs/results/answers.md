# Answers on the test split

31 December 2026. All 131 test questions inside their own document, and the 94 that make sense without naming a document over the whole collection. Answers were written by `nvidia/nemotron-3-ultra-550b-a55b` (NVIDIA NIM) and rated by an AI judge, `nemotron-3.5-super`, **which belongs to the same model family**. No person has rated them.

| | Whole collection | One document |
| --- | --- | --- |
| Answerable questions | 79 | 109 |
| Answered | 68 | 96 |
| Fully correct | 52 (76% of answered, 66% of asked) | 76 (79%, 70%) |
| Partly correct / wrong | 9 / 7 | 9 / 11 |
| Right page cited | 52 of 68 | 87 of 96 |
| Unanswerable questions | 15 | 22 |
| Refused outright | 8 | 16 |
| Said the document does not state it | 7 | 6 |
| Invented an answer | 0 | 0 |
| Language matches | 74 of 75 | 99 of 102 |
| Script matches | 74 of 75 | 100 of 102 |

**Fully correct by language** (asked / answered / correct): whole collection: English 27/24/18, Hindi 17/14/11, Marathi 21/19/14, Roman letters 14/11/9.

**The "check this sentence" marks** appeared on 3 of 128 correct answers and 8 of 36 imperfect ones. They rarely disturb a right answer and miss most mistakes.

**Mistakes, whole collection.** Of 27 questions without a fully correct answer, 11 ask for an area, a date, a seat count or a fee. For 5 questions the right page was not among the passages. 11 answerable questions were declined, 3 by the threshold and 8 by the model.

**Fluency** got the top score for every answer, so that rating says nothing. The run also writes a `.rating.csv` for people to fill in; rate it before quoting any fluency figure.

```
python -m eval answers --split test --questions bench/questions.jsonl --scope collection --yes --pause 1
python -m eval answers --split test --questions bench/questions.jsonl --scope document --yes --pause 1
python -m eval judge answers eval/results/answers-test-*.json
```
