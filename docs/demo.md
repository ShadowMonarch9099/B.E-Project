# Demo guide

A ten-minute demo of Sakshya with real public documents. The answers below were recorded on 31 December 2026 in the finished app on the team laptop, with the answer model on the same computer (Gemma 4 E4B) and the app's outside access blocked. Each question was asked at least twice and the answer compared with the page.

These are demo questions, chosen because we know the pages. They are not a measurement of accuracy: for that, see [results/final-checks.md](results/final-checks.md).

## Before the audience arrives

1. Plug the laptop in and close other programs. The app and its model need about 10 GB of memory.
2. Double-click `start.bat` and wait for the browser to open.
3. **Add documents:** `sppu-01.pdf`, `mh-gr-04.pdf`, `mh-gr-07.pdf`, `kop-notice-04.pdf`, `nhm-asha-en-06.pdf` and `nhm-asha-hi-01.pdf`, from `data/bench/docs/`. The files are public but not in git. If the folder is empty, download them:

   ```powershell
   cd backend; .venv\Scripts\python.exe -m app.bench fetch
   ```

   Add them the day before: scanned files take several minutes to read.
4. Ask one question, such as `what is this circular about` on `sppu-01`. The first one takes about a minute, because the models load.

## The demo

"Answer" is the time until the answer is complete. The words appear on screen earlier, as they are written. "Checked" is when each sentence has been compared with its page.

| # | Document | Type this | What comes back | Page | Answer / checked |
| --- | --- | --- | --- | --- | --- |
| 1 | `mh-gr-04`, Shiv Bhojan order, Marathi | `thali price` | ₹50 in urban areas, ₹35 in rural areas, ₹10 paid by the person eating | 2 | 12 / 15 s |
| 2 | same conversation | `and in villages?` | ₹35 | 2 | 17 / 20 s |
| 3 | same conversation | `chicken price` | **Not found**, with the nearest pages | – | 10 s |
| 4 | `mh-gr-07`, scholarship order, read with OCR | `pardeshi shikshanasathi shishyavrutti yojanet 2026-27 sathi kiti umedvaranchi nivad zali?` | 21 candidates, in Marathi in English letters. **Show in Devanagari** switches the script | 2 | 20 / 26 s |
| 5 | `kop-notice-04`, scanned Marathi notice | `What area of C.T.S. No. 20806 at Shahapur is to be acquired for the playground?` | 1327.74 sq.m., although the page has it as १३२७.७४ | 1, 3 | 23 / 27 s |
| 6 | `nhm-asha-hi-01`, scanned Hindi module | `आयुष्मान भारत कार्ड बनवाने के लिए कौन से दस्तावेज़ चाहिए?` | **Not found**. The module never mentions Ayushman cards | – | 10 s |
| 7 | **All documents** | `who can i complain to about caste discrimination` | The Head of Department, then the university's committee | `sppu-01`, 1 | 16 / 20 s |

Times vary with what else the laptop is doing: the same questions took from 10 to 30 seconds. Wording can vary too.

After an answer, click its page label. The page opens beside it with the passage highlighted. Do this at least once, best on question 5, where the page is a scan.

## What each question shows

- **1:** two loose words are enough, and an English question finds a Marathi page.
- **2:** a follow-up is understood from the question before it.
- **3 and 6:** Sakshya says it did not find the answer. This is the feature to point out.
- **4:** Marathi typed in English letters, and a file whose own text is garbled, so it was read with OCR.
- **5:** an exact number matched across scripts on a scan.
- **7:** the user does not know which file holds the answer.

## An honest one to show

On `nhm-asha-en-06`, ask `ghar pe delivery hui to ASHA ko newborn ke liye kin dino par visit karna hai?` (25 / 28 s).

The answer cites the right page (45) but is **incomplete**: it gives the first 24 hours and day 2, and leaves out the visits on days 3, 7, 14, 21 and 28 that the same page lists. It did so all four times we asked. This is why every answer links to its page: open it and show the full list.

## If something goes wrong

| What you see | What to do |
| --- | --- |
| "Getting ready…" at the top | The models are loading. You can ask, but the first answer is slow |
| "Sakshya is not responding" | Wait a few seconds, it reconnects by itself. If not, run `stop.bat`, then `start.bat` |
| An answer takes too long | Check that no document is still being read: reading and answering share the processor, and one answer took over two minutes while a scan was read. Press the stop button and ask again when it is ready |
| A different answer from this page | Open the cited page and say what it states |

For the technical view (why a page was chosen, OCR figures, removed sentences), open `http://localhost:3000/?details=on`. `?details=off` hides it again.
