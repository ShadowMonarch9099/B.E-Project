# Final checks of the finished app

31 December 2026. The app as it ships: Gemma 4 E4B writes every answer on the laptop, and no answer service is used. The pass marks were fixed before the runs. When a check failed, its cause could be repaired once and the check repeated once.

| Check | Pass mark | First run | Final |
| --- | --- | --- | --- |
| 1. Upload: typed and scanned PDFs in English, Hindi and Marathi, a Word file, a page photo; each must also answer a question | 8 of 8 | 6 of 8 | **8 of 8** |
| 2. The complete path on the screen, with the app's outside access blocked: 3 questions per language | 9 of 9 | 8 of 9 | **8 of 9: not met** |
| 3. Language of the question: English, Hindi, Marathi, and Hindi and Marathi in Roman letters | 57 of 60 | 60 of 60 | **60 of 60** |
| 4. A right page is cited, of the answers given to 109 answerable test questions; at most 20 refused | 90% | 89 of 98 (90.8%), 11 refused | **met on the first run** |
| 5. Unanswerable test questions end in "Not found" | 22 of 22 | 20 of 22 | **22 of 22** |

## What was repaired

- **Check 1.** Tesseract dropped most cells of scanned tables with ruled lines, amounts included. The lines are now removed before reading (`without_rules` in `backend/app/ocr.py`). On 12 real scanned pages with table lines, letters read with confidence rose from 9,489 to 10,613. The benchmark's own index was read before this repair and was not read again.
- **Check 5.** Two replies did not invent anything, but were no answers either. One copied a blank date from the page; the other said the asked-for amount "remains in the account" without giving it. A reply without a figure to a question that asks for one is now "Not found" (`lacks_the_value` in `backend/app/answer/declined.py`). Replayed on 881 saved replies to answerable questions, the rule hides 3; all 3 were garbled and gave no figure. One of them is in check 4, so that check would now read 97 answers and 12 refusals.

## What still fails

- **Check 2.** "navin nal jodni sathi kiti paise lagtat" (the fee for a new tap connection, Marathi in Roman letters) ends in "Not found" although page 2 holds the fee. The repair tried for it did not help and was taken out.
- **A right page is not yet a right answer.** An AI assistant compared the 98 answers of check 4 with the reference answers: 75 right (77%), 9 partly right, 14 wrong. Most wrong ones give a date or an area from another row or another notice. The reader has to open the cited page.
- **Speed.** On the test questions the median was 12.8 s to the answer and 15.7 s with the check for doubtful sentences; 95% came within 19.4 s. A Roman-letters question late in a long conversation took 36 s.

## How far to trust this

- An AI assistant wrote the uploaded files and the questions of checks 1 to 3. The questions of checks 4 and 5 come from Sakshya-Bench, which AI models wrote and no person has verified.
- This is the second use of the test split (the first is [answers.md](answers.md)). The repair for check 5 was made after seeing its two misses, and the repeat uses the same 22 questions, so it shows that the repair works, not how it does on new questions.
- Outside access was blocked for the app only; the laptop stayed connected.
- Later the same day, how follow-up questions are sent to the model and when it is asked again for a missing page number were changed ([decision log](../Review2_Plan.md)). Check 5 was repeated on the final code: 22 of 22. Checks 1 to 4 were not repeated.

```
python -m eval.language_check
python -m eval answers --split test --questions bench/questions.jsonl --scope document --yes
```
