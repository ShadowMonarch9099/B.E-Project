# Can the checks tell a right answer sentence from a wrong one?

> These questions were written by a language model and checked by AI models, not by people. Read the numbers as a comparison of systems on one AI-made test set, not as human-verified accuracy.

- **Command:** `python -m eval claims run` · **date:** 2026-12-31T04:03:51+00:00
- **Claims:** `bench/claims.jsonl`; thresholds lose 5% of right sentences on the 231 train and dev claims; the table is the 108 test claims

| Check | Right sentences hit | One fact altered: caught | in English | in Hindi | in Marathi | True but off the question: caught |
| --- | --- | --- | --- | --- | --- | --- |
| Figure check (in the app: removes) | 1% | 27% | 17% | 29% | 33% | – |
| NLI, whole passage | 6% | 30% | 51% | 32% | 10% | – |
| NLI, three-sentence windows | 6% | 35% | 63% | 29% | 17% | – |
| NLI, windows, in English | 7% | 41% | 43% | 35% | 43% | – |
| NLI, both languages averaged (in the app: marks) | 6% | 47% | 63% | 35% | 43% | – |
| Close to the question (in the app: marks) | 3% | 3% | 3% | 0% | 5% | 74% |
| **Figure check and both-language NLI together** | 6% | 60% | 66% | 52% | 62% | – |

The last column is for the question check alone: the others compare a sentence with the passage it cites, and an off-question sentence really is on the page it cites. Its test claims are fewer (77), because not every document has a second question in the same language.
