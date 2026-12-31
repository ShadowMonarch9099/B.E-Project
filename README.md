# B.E. Final Year Project: Multilingual Document Intelligence (RAG)

Final year B.E. project, Department of Artificial Intelligence & Data Science, MMCOE Pune (SPPU).

A citation-grounded Retrieval-Augmented Generation system for private English, Hindi and Marathi document collections (native PDFs, DOCX and scanned documents), with page-level citations and abstention when evidence is insufficient.

**Team:** Tanmay Gosavi, Kush Honkalse
**Guide:** Mr. Rishikesh C. Yeolekar

## Contents

| File | Description |
| --- | --- |
| `Abstract.pdf` | Project abstract |
| `Sakshya_Project_Report.docx` / `.pdf` | **Final project report** (certificate page unsigned) |
| `Sakshya_Paper_Draft.docx` / `.pdf` | Short paper, draft for the authors to revise |
| `Sakshya_Synopsis_Dec2026.docx` / `.pdf` | **Project synopsis (current)**, December 2026 |
| `Multilingual_RAG_Project_Synopsis_Enhanced.pdf` | First synopsis, kept for reference |
| `Multilingual_RAG_Research_Gaps_Enhanced.pdf` | Literature review and research gaps (current) |
| `RAG_Project_Detailed_Plan_v2.pdf` | Detailed implementation plan |
| `Sakshya_Review3_Final.pptx` | **Final review presentation** with test results and speaker notes |
| `Sakshya_Review_Dec2026.pptx` | Earlier review presentation (30 December 2026) |
| `docs/results/` | Every measured result, with the command that produced it |
| `backend/bench/` | Sakshya-Bench: the questions, splits and document list |
| `notebooks/t4_speed.ipynb` | Speed test for a free Colab GPU (not run yet) |
| `docs/Review2_Plan.md` | **Current project plan (Sakshya) for Review 2.** Supersedes the plan v2 PDF and Review 1 deck where they disagree |
| `docs/prebuilt_models.md` | Prebuilt models for detection and extraction, mapped to the plan's stages |
| `docs/sakshya.html` | Review of the plan and the "Sakshya" counter-proposal (open in a browser) |
| `docs/demo.md` | The four walkthrough scenarios run on real Sakshya-Bench documents |

## The app (Sakshya v1.0)

What works now, by plan section:

- **Type detection** (§6.1 step 1): any file is identified from its content (Google Magika), not its name.
- **Stored documents** (§6.2, §6.8): PDF, DOCX and scans (PNG, JPEG, TIFF) are stored under `data/uploads/<document id>/` (gitignored), keyed by their SHA-256 so a second upload of the same file is recognised. Documents, pages and their text live in PostgreSQL 16 + pgvector and survive a restart of both servers.
- **Background ingestion** (§6.2 steps 1–3): every page is read, from the text layer when it is usable and with OCR otherwise. Status moves *queued → processing → indexed* (or *failed*), and each card shows "Indexing… page 12 of 40". Unfinished documents are picked up again when the backend restarts. One worker ingests queued documents in turn, so a batch of uploads never blocks the API.
- **OCR** (§6.2 step 2): Tesseract (Marathi, Hindi, English) at 300 DPI on every page, with per-word confidence and boxes converted to PDF points. Low-confidence pages get a "Check the page" badge. **Ruled tables** are read with their lines removed, because Tesseract otherwise drops many of their cells, amounts included (`without_rules` in `backend/app/ocr.py`); on 12 real scanned pages with table lines this read 12% more letters with confidence.
- **Text layers that cannot be trusted** go to OCR instead: Devanagari typed in legacy fonts (Kruti Dev, DVB-TT Surekh, Shivaji, …: "भारत" stored as "Hkkjr"), and Unicode Devanagari whose conjuncts were written as stray characters ("राष्ट्रीय" stored as "राʊȄीय"). The second kind was found in the team's sample GRs. A third kind is subtler: every character is valid Devanagari but the wrong one ("शासन निर्णय" stored as "िासन वनणवय", "मुंबई" as "मुांबई"). So for every PDF with Devanagari text, the page with the most Devanagari among the first six is also read with OCR, and if fewer than 85% of its text-layer words are words OCR read too, the document's Devanagari pages are read with OCR (the card says so). Clean text layers (Wikipedia's PDF export of a Marathi and a Hindi article) agreed on 92–97%; every "native" Maharashtra GR and collectorate notice we collected agreed on only 31–73% (`backend/app/ingest/textcheck.py`).
- **Scans with a junk text layer** also go to OCR: some notices carry the output of an earlier, failed OCR run ("F6Rrq YIRFT TE a fal{Fl…"), which used to be indexed as if it were the page. A page that is one large image and whose text layer has under 50% word-like tokens is read again (such pages measured 15–29%, usable ones 80% or more; `is_junk_scan` in `backend/app/legacy_fonts.py`). A page on which Tesseract times out is marked and skipped instead of failing the whole document. A page that reads badly is tried at 90°, 180° and 270° and kept in the orientation that reads best, so sideways scans are read too.
- **DOCX** (§6.2 step 3) is converted to PDF with LibreOffice headless, or with Microsoft Word on Windows, so citations point to real pages. The words come from the DOCX itself, because Word's PDFs garble Devanagari. Without either, a DOCX is read paragraph by paragraph and its card says so.
- **Page-anchored chunks** (§6.2 steps 5–7): each page is split on paragraph and sentence boundaries into passages of about 200–350 tokens (counted with multilingual-E5's own tokenizer), with a one-sentence overlap inside the page. **A chunk never crosses a page**: a paragraph that runs onto the next page becomes two chunks, each citing its own page. Every chunk stores its page, paragraph and position, the boxes of its lines (PDF points, from PyMuPDF words or from Tesseract word boxes), its source (native / ocr / docx), mean OCR confidence and script. The sentence splitter knows common abbreviations ("Survey No. 142", "क्र. १४२", "दि.") so it does not cut there.
- **Normalization** (§6.2 step 5): the IndicNLP normalizer for Devanagari, Unicode NFC, and Devanagari digits mapped to ASCII (१४२ → 142) in the indexed text; the original text is kept for display.
- **Language of each passage** (§6.2 step 4): IndicLID labels every chunk English, Hindi or Marathi and keeps both Hindi and Marathi scores (they share a script and are often close on short or OCR'd text); each page takes the most common language of its chunks, and each card shows the document's language mix.
- **Indexes over the chunks** (§6.2 step 8):
  - *Lexical*: BM25 (the `bm25s` library) over IndicNLP word tokens, and a second BM25 over character 3–5-grams of each word, which still match OCR-damaged or inflected words. Built in memory from the database and rebuilt when the indexed chunks change. PostgreSQL full-text search is not used, because it has no Marathi configuration.
  - *Dense*: [multilingual-E5-base](https://huggingface.co/intfloat/multilingual-e5-base) with its `passage: ` / `query: ` prefixes, vectors in pgvector with an HNSW index (cosine). `SAKSHYA_EMBED_MODEL=intfloat/multilingual-e5-large` switches to the large model (a budget variable in the plan); each model keeps its own vectors and HNSW index.
  - *English shadow* (for the translate route): every Hindi or Marathi chunk is translated to English (IndicTrans2, or NLLB-200 until IndicTrans2 is available) and embedded with the same E5 model; English and Latin-script chunks are copied as they are. It is built right after a document becomes searchable, because translation is the slowest step on a CPU, and its progress shows on the card. `SAKSHYA_SHADOW_INDEX=off` skips it.
  - Documents indexed before a stage existed are brought up to date in the background at startup (language, vectors for the current model, English index).

### Asking questions

**The screen** has three panes on a wide window: your documents on the left (add files, see them being read, pick one, delete one, or **Clear all**, which deletes every document and its conversations after a confirmation), the conversation about the selected document in the middle, and the cited page on the right. On narrower windows the page opens over the conversation; on phones the panes stack. A **Technical details** switch in the header (off by default, remembered in the browser) adds what the research needs to see: each document's file analysis, OCR figures, language mix and page text, the router's "Why this route" panel, removed sentences, rewritten figures and the model that wrote each answer.

Pick a document on the left and ask in English, Hindi, Marathi or romanized text in the box under the conversation. For each question:

**The question does not have to be precise** (decision log, 2026-12-30; `backend/app/answer/find.py`). It is first classified by local rules (`retrieval/intent.py`):
- *About the whole file* ("what is this about", "iss document me kya hai", "हे कशाबद्दल आहे?"): instead of searching for one passage, Sakshya reads the opening and a sample across the file (`retrieval/overview.py`).
- *Short or broad* ("thali price", "camera rules"): searched as typed; if the evidence is weak, spelling is corrected against the words in the document and the answer model proposes the question in the document's own words, which are searched too (`retrieval/rewrite.py`). If it still scores low, the answer model reads the closest passages and says whether they cover it, instead of the gate refusing.
- *Follow-ups* ("and in villages?") are completed from the earlier questions.
- *Precise questions* keep the strict evidence gate, after one more try with other wordings.

The app shows "Read as: …" when the question was reinterpreted, starter questions taken from the document's text (`retrieval/suggest.py`, no model), **All documents** at the top of the library to search every file at once, and suggestions instead of a dead end when nothing is found. The answer model on this computer proposes the wordings; `SAKSHYA_REWRITE=off` keeps the local steps only.

1. **Understand the question** (§6.3, N2): IndicLID tells the language and whether a Latin-script question is English or romanized Hindi/Marathi; IndicXlit writes a romanized question in Devanagari ("RUSA yojanet kendra ani rajya hissa kiti aahe?" → "RUSA योजनेत केंद्र अनी राज्य हिस्सा किती आहे?"); a Hindi or Marathi question is also translated to English ("How much is the Union State's share in RUSA?"); numbers, dates and IDs are pulled out with Devanagari digits mapped to ASCII (१४२ → 142) for exact matching. These *views* and the code-mix ratio are stored in `query_logs`.
2. **Choose a route and retrieve** (§6.4, §6.5). Three routes exist: *direct* (E5 over the chunks as written, with every view), *translate* (the question in English against the English shadow index; it falls back to direct when a document has none) and *hybrid* (E5 once per view, BM25 over words and over character n-grams with all views, and, when the question has numbers or IDs, the chunks that contain them as whole tokens; 3,00,000 and 300000 count as the same number; fused with weighted reciprocal rank fusion: dense 1.0, words 1.0, characters 0.6, exact 0.8). Each returns its top 40 within the chosen document.
   **The router** chooses the route. Two exist. The **trained** one (N1, the default) predicts with boosted regression trees how well each route will rank the right pages, and takes the best (`backend/app/retrieval/learned.py`; trained by `python -m eval train` on the training split only). The **rule-based** one (`SAKSHYA_ROUTER=rules`) uses the cheap features the plan lists: the question's script, language and IndicLID confidence, romanized flag, code-mix ratio, length, numbers/IDs and question type; the searched documents' language mix, share of scanned pages and OCR confidence; the OCR confidence of the top dense hits; and whether the English index is ready. Ordered rules: numbers or IDs → hybrid; romanized or code-mixed → hybrid; best matches on low-confidence scans → hybrid; question and documents in different languages → translate; same language, no IDs → direct; otherwise hybrid. Every route's top three candidates are also reranked (the *probe*); if another route's evidence beats the rule's choice by 0.30 or more, that route is used instead. Under each answer, **"Why this route"** shows the rule in words, the views, the features and each route's probe score. All of it goes to `query_logs`. **On the test split neither router beat simply always using the hybrid route** (nDCG@10 0.789 trained, 0.794 rules, 0.798 always hybrid; no real difference), so routing is a research result here, not a gain in quality. A route can be forced with `{"route": "translate"}` in the message body (for evaluation and demos).
   **OCR-aware fusion** (N3, §6.6): in the hybrid route, a chunk from a page below 85% OCR confidence gets up to 2.5× the weight from the character n-gram list and down to half from the word list.
3. **Rerank** with the pretrained multilingual cross-encoder [`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) (used as-is; each passage, as written, is scored against the question as typed and its Devanagari view, keeping the higher score) and keep the top 6. Every route uses the same reranker, so the routes differ only in the candidates they find.
4. **Evidence gate** (§6.7 step 1, N4): if the best reranker score is below **τ = 0.15** (`SAKSHYA_GATE_TAU`), Sakshya **abstains without calling the answer model** and shows the nearest pages. A document small enough to go to the answer model whole (at most the 6 passages it is sent; `SAKSHYA_SMALL_DOC_CHUNKS`) is not gated: the reranker scores broad questions low ("are there any technical skills in this resume?" scored 0.012 against the passage that lists them), so the model reads the whole document, says if it does not cover the question, and the citation check still applies.
5. **Answer** with a model on this computer (see [The answer model](#the-answer-model)). No question or passage is sent to an API, even when keys are set. The model gets the 6 best passages, numbered, and the language to answer in; it ends every sentence with the number it relies on, which becomes the citation chip ("p. 4", with a dashed *check* mark when the page was a low-confidence scan). **Table rows are put back together first** (`backend/app/answer/rows.py`): a PDF or scan gives a table as loose cells, so cells at the same height are joined into one line, "7107 | Solapur | Mungashi | 86.55". Answers stream to the browser over Server-Sent Events, and follow-up questions see the earlier turns. **"Not found"** is decided at four points: no passage is close enough; the model declines; the model's reply only says that the document does not state it (`backend/app/answer/declined.py`); or no sentence survives the citation and number check. **Hosted models are optional**: `SAKSHYA_LLM_PROVIDER=auto` uses Groq, OpenRouter and NVIDIA NIM as fallback when the local model fails (order `SAKSHYA_LLM_ORDER`), and `anthropic` uses the Claude API. The question and its passages are then sent to the provider that answers, which the ask bar names.

6. **Verify** (§6.7 steps 3–4, N4 and N5). Every sentence must carry a citation: the answer is split into sentences, a sentence counts as cited when any part of it falls in a text block the API cited, and uncited sentences are removed (the answer lists them, struck through, under "sentences removed"). **Every number** of two or more digits in a kept sentence must also occur in a passage that sentence cites (Devanagari digits read as ASCII, commas and separators ignored): a figure written differently is rewritten exactly as the page has it (the model once wrote 13,27.74 for १३२७.७४, i.e. 1327.74), and a sentence with a figure from none of its passages is removed. If no sentence survives, or fewer than a third do, the answer is withheld and Sakshya shows the nearest pages instead. **The answer appears first and this last check follows** a few seconds later. **Doubtful sentences are marked, not removed** (`backend/app/answer/doubt.py`): a multilingual NLI model compares each sentence with the passage it cites, in the original language and in English, and a sentence the page may not support gets a dashed *check this sentence* mark. If no sentence is close to the question, the answer says that it may not answer it. On the test part of our claim set, together with the figure check, this caught 60% of sentences with one altered fact and marked 6% of right ones; it caught 74% of true but off-question sentences and marked 3% of right ones. That is not reliable enough to delete text, so the reader decides. Then **script fidelity**: the answer's language and script are compared with the question's (IndicLID); romanized in → romanized out, with a **Show in Devanagari** toggle (IndicXlit); a wrong script is repaired with IndicXlit, and a wrong language by asking the answer model to rewrite its own sentences one for one, accepted only if every sentence keeps its figures (otherwise the answer is shown as written, with a note); every sentence keeps its citations. NLLB-200 is not used to repair answers: on 2026-10-04 it turned a correct Marathi answer into English with an invented sentence. What was checked and repaired is stored in `query_logs.verification` and `query_logs.fidelity`, and the answer says when it was repaired.

**Opening the evidence** (§6.8): a citation chip, a nearest page in an abstention, or a document's *Open* (eye) button opens the original page in the right-hand pane (on narrower windows a side panel, full screen on phones), with the cited passage highlighted. The page is drawn with [pdf.js](https://mozilla.github.io/pdf.js/) (`pdfjs-dist`), and the highlight boxes are the chunk's line boxes in PDF points (from PyMuPDF words on native pages, from Tesseract word boxes on scanned, legacy-font and broken-text pages, and from the converted PDF for DOCX and images). A DOCX that could not be converted shows its paragraphs with the cited one marked. Keyboard: `Esc` closes, `←`/`→` change page, `+`/`−` zoom; focus moves into the panel and back to the chip on close. Pages from low-confidence scans carry a "Check the page" note.

Every question is written to the `query_logs` table: the question, its views and features, the route and the router's reason, every route's probe scores, the candidate lists with each source's rank and score, reranker scores, the gate decision, whether the model was called, the model's usage, and the latency of each stage. These rows are raw material for evaluation and for training the router again on real use.

### Sakshya-Bench (plan §8)

**399 questions over 74 public documents, written and checked by AI models, not yet by people.** A language model drafted each question from one page, a second model answered it without seeing the first answer, and an AI assistant removed 61 poor drafts. The two models chose the same gold page for 86.4% of 419 questions (κ 0.86). That is agreement between models and must not be quoted as agreement between people. 65 questions are marked `for_people`: load them into `/annotate` with `python -m app.bench import` and check them. The rules, the models and the choices fixed before the test split was opened are in [docs/annotation_guideline.md](docs/annotation_guideline.md); the questions are in `backend/bench/questions.jsonl`.

- **Documents.** `backend/bench/manifest.json` lists the public documents: title, source URL and the page it was listed on, publisher, licence note, language(s), and, once fetched, SHA-256, size, page count and text layer (native, scanned, legacy font, broken). They are Maharashtra GRs, district collectorate notices (land acquisition, Lok Adalat, electoral rolls) from Kolhapur, Solapur, Bhopal and Patna, National Health Mission ASHA modules in English and Hindi, an SPPU notice and the English text of the Constitution (diglot pocket edition, 2024). None of the sources states an open licence, so the files are **not** in git: `fetch` downloads them again from the source to `data/bench/docs/` and warns if a file changed (different SHA-256).
- **Questions.** The **Sakshya-Bench** link in the header opens `/annotate`. An annotator writes a question (or checks a drafted one), picks its slice (same language, cross-language, romanized/code-mixed, unanswerable), and selects the evidence span on the gold page; the span's boxes are taken from the page's word boxes. A question drafted by an LLM enters this page as a *draft*, and the page's export contains only questions that a person has verified. The published file `questions.jsonl` is the AI-checked set and says so.
- **Double annotation by people.** About 15% of questions (a fixed hash of the question id) go to a second queue. The second annotator sees the question but not the first answer, and cannot be the first annotator. `stats` reports Cohen's κ on the gold page and token-F1 on the spans.
- **Splits are by document** (about 50 / 15 / 35% train / dev / test, within each language and scanned/native group) and are frozen before any tuning: after `freeze`, the test split cannot change and documents added later go to train or dev only.

```bash
cd backend
.venv/bin/python -m app.bench fetch            # download the documents, record SHA-256, pages, text layer
.venv/bin/python -m app.bench upload           # add them to the running app (for annotation)
.venv/bin/python -m app.bench facts            # record each document's language mix and OCR share
.venv/bin/python -m app.bench splits           # assign document splits
.venv/bin/python -m app.bench freeze           # freeze them (once, before tuning)
.venv/bin/python -m app.bench stats            # counts, agreement, manifest summary
.venv/bin/python -m app.bench export bench.jsonl   # verified questions with gold page, span, boxes and split
```

The same data is available over HTTP: `POST/GET /api/bench/questions`, `POST /api/bench/questions/{id}/verify`, `GET /api/bench/second?annotator=…`, `POST /api/bench/questions/{id}/second`, `GET /api/bench/stats`, `GET /api/bench/export` (JSONL) and `GET /api/bench/manifest`.

### Evaluation harness (plan §9)

`backend/eval/` measures everything in plan §9 that can be measured without people, and writes a report in which every table names its split, its number of questions and the command that produced it:

```bash
cd backend
.venv/bin/python -m eval run --split dev               # retrieval: RQ1 routes, baselines, ablations, abstention
.venv/bin/python -m eval tau eval/results/<run>.json   # re-choose τ from the dev risk–coverage curve
.venv/bin/python -m eval noise --split dev             # Recall@20 under synthetic OCR noise, 5–30% CER
.venv/bin/python -m eval cost --split dev              # what an answer run would send, in tokens (and US$ with prices set)
.venv/bin/python -m eval answers --split dev --yes     # answer-level metrics; calls the answer model
.venv/bin/python -m eval known-item --n 100            # sanity check only (see below)

.venv/bin/pip install -r requirements-eval.txt                  # for training and the public sets
.venv/bin/python -m eval train <train run> --dev <dev run>      # learned router and learned gate
.venv/bin/python -m eval claims run                             # can the checks tell right sentences from wrong ones?
.venv/bin/python -m eval public --set indicqa-mr --n 300        # IndicQA (hi, mr) and MIRACL-Hindi
.venv/bin/python -m eval judge answers <answers.json>           # an AI judge rates the answers (labelled as such)
```

- **Retrieval** (no API calls): Recall@5/20, MRR@10 and nDCG@10 at page level, per question language, document type (native/scanned), slice and question type; the oracle bound (best route per question); the router's choices; p50/p95 latency per stage and peak RAM. Reranker and query-embedding scores are cached across systems, so latencies come from the first system run on each question.
- **Systems**: Sakshya (router), each fixed route with the full stack (§9.2 baseline 4), vanilla dense E5 without reranker or gate (baseline 1), translate-only (2), hybrid without reranker or gate (3), and the ablations −transliteration, −digit normalization (question side), −OCR-aware weighting, −reranker, −gate (§9.3). The evidence checks are measured on their own by `claims`, and answers by `answers`; E5-large needs the collection re-embedded with `SAKSHYA_EMBED_MODEL`.
- **Comparisons** use paired bootstrap intervals (1,000 resamples over questions); a difference is marked real only when its 95% interval excludes zero.
- **Abstention and risk–coverage**: abstention precision/recall, AURC and the curve (SVG); `tau` picks the lowest threshold whose risk stays under a target on the dev split, and refuses the test split.
- **The test split** can only be evaluated once the splits are frozen (`python -m app.bench freeze`).
- **Answers** (`answers`) go through the app's real answer path and report page-level citation precision/recall, answer-level abstention, the share of sentences the verifier removed, language and script match before repair, tokens, provider and latency, and write a CSV sheet for the human ratings (correctness on a 3-point scale, fluency, unsupported sentences). It prints the estimate first and sends nothing without `--yes`; set `SAKSHYA_PRICE_IN` / `SAKSHYA_PRICE_OUT` (US$ per million tokens) for a cost, and `--pause` to stay under free-tier rate limits.
- **Known-item** queries (a sentence copied from a page must find that page; `--translate` machine-translates it to English) are an automatic **sanity check of the harness and indexes, not a result**: they are not questions a person asked, and copied sentences favour lexical matching. Their reports say so at the top.

Results go to `backend/eval/results/` (gitignored); reports quoted in the project are copied to `docs/results/` with their command.

**How τ was chosen.** τ = 0.15 started as a hand-set value from 24 questions (`backend/tools/gate_probe.py`). On the dev split of Sakshya-Bench it kept 81 of 85 answerable questions and refused all 37 questions asked of an unrelated document, but only 2 of 15 that are close to the topic yet unanswered. We trained a gate on more signals (`python -m eval train`) and it was no better (AURC 0.134 against 0.124, lower is better), so the threshold stays; `SAKSHYA_GATE=learned` switches to the trained gate. On the test split over the whole collection the threshold wrongly refused 3 of 79 answerable questions and stopped 3 of 15 near misses. The rest of the near misses are left to the answer model, which is told to say when the passages do not answer.

**API keys are not needed.** To use a hosted model anyway, copy `backend/.env.example` to `backend/.env`, set `SAKSHYA_LLM_PROVIDER=auto` and any of `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `NVIDIA_API_KEY`, and restart the backend. `cd backend && .venv/bin/python -m app.llm models` lists the models each key can use. `backend/.env` is gitignored; keys are read on the server and never sent to the browser or logged.

**Cost.** On the test split an answer took about 2,800 input and 50 output tokens on average with Nemotron 3 Ultra (whole collection), on NVIDIA's free tier. An earlier estimate: `python -m eval cost` puts a first question at about 1,950 input tokens (6 passages of the indexed collection plus the instructions, counted with the multilingual-E5 tokenizer; provider tokenizers often count Devanagari as 2–3 times more) and about 1,100 output tokens, most of them the reasoning of a model such as gpt-oss. The price depends on the provider and model (see each provider's price page): free tiers cost nothing but are rate-limited; at, for example, $0.15 / $0.60 per million input / output tokens that is about US$0.001 a question (about US$0.40 for 400 questions), and on Claude Opus 5.5 ($4 / $20) about US$0.03. Abstained questions cost nothing. Real token counts are logged in `query_logs.llm.usage`. **Measured on 2026-10-04** (Groq, `openai/gpt-oss-120b`, the four demo questions of `docs/demo.md`, each the first in its conversation): 1,911–2,871 input and 189–542 output tokens per answered question. Time from question to verified answer: 3.7 s (English question over a Marathi scan) to 20 s (Hinglish, which also needs transliteration and translation of the question), measured while the English shadow index was being built in the background; the answer model itself took 1.4–2.0 s.

**Latency on this laptop** (x64 Python under emulation on a Snapdragon X Elite, plugged in, 31 December 2026): a median of 8.3 s from question to checked answer with the hosted model and 11.0 s with the small local model (E2B), over 13 development questions on the whole collection. The finished app with E4B took a median of 12.8 s to the answer over the test questions. The first question after a start takes over a minute, because models load; ask one warm-up question before a demo. Details and memory use: [docs/results/speed.md](docs/results/speed.md). An earlier version set `OMP_THREAD_LIMIT=1` for the whole process to keep parallel Tesseract runs single-threaded, which also capped PyTorch and CTranslate2 at one thread and made retrieval about five times slower; the limit now applies to Tesseract only.

**Models** (all used as-is; see `docs/prebuilt_models.md` and the decision log in `docs/Review2_Plan.md` §16): Google Magika (type detection), Tesseract (OCR), multilingual-E5-base (dense retrieval), mmarco-mMiniLMv2 (reranking), [AI4Bharat IndicLID](https://github.com/AI4Bharat/IndicLID) FastText models (language ID; 169 + 229 MB, downloaded on first use to `data/models/indiclid`), [AI4Bharat IndicXlit](https://huggingface.co/ai4bharat/IndicXlit) (transliteration; run in plain PyTorch because the fairseq package does not install on Python 3.11 / Windows), and for translation [IndicTrans2](https://huggingface.co/ai4bharat/indictrans2-indic-en-dist-200M) when `HF_TOKEN` is set for an account that accepted its terms, otherwise [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M) (CC-BY-NC 4.0), converted to CTranslate2 int8 on first use (2.5 GB download). Of the models, only the small router and gate (boosted trees, `backend/app/retrieval/learned/*.json`) are trained by us.

| Folder | What it is |
| --- | --- |
| `backend/` | FastAPI service (endpoints below); Alembic migrations in `backend/migrations`; `backend/tools/` small command-line tools |
| `frontend/` | Next.js + TypeScript site: upload, document cards, the conversation thread, the PDF viewer |
| `data/` | Uploaded originals and downloaded models (created at runtime, gitignored) |

| Endpoint | What it does |
| --- | --- |
| `GET /api/health` | Detector, OCR, database, DOCX converter and model status |
| `POST /api/detect` | Detect file types (multipart `files`); nothing is stored |
| `POST /api/ocr` | OCR one PDF or image (multipart `file`, first 10 pages); nothing is stored |
| `POST /api/documents` | Store a PDF, DOCX or image (multipart `file`) and start ingesting it: `201` new, `200` duplicate, `422` detected but not ingestible |
| `GET /api/documents` | All documents with status and progress |
| `GET /api/documents/{id}` | One document: status, facts, page list |
| `GET /api/documents/{id}/pages` | Every page's text, source and OCR confidence |
| `GET /api/documents/{id}/file` | The PDF the viewer opens (`?original=true` for the uploaded file) |
| `POST /api/documents/{id}/reindex` | Detect and ingest the stored file again |
| `DELETE /api/documents/{id}` | Delete the document, its pages and its files |
| `GET /api/search?q=…&doc_id=…&k=10` | Top hits from each index (BM25 words, BM25 character n-grams, E5 dense), for checking retrieval |
| `GET /api/search/route?q=…&doc_id=…&route=…` | One route (`direct`, `translate`, `hybrid`, or `auto` for the router's choice and its reason) end to end without answering: views, candidates, reranking, gate |
| `POST /api/conversations` | Start a conversation about a document (`{"doc_id": …}`) |
| `GET /api/conversations?doc_id=…` · `GET /api/conversations/{id}` | List conversations; one conversation with its messages |
| `POST /api/conversations/{id}/messages` | Ask (`{"question": …}`, optionally `"route"`); the answer streams back as Server-Sent Events (`status`, `retrieval`, `delta`, `answer`, `done`) |

### Run it with Docker (Windows, macOS or Linux)

You need only [Docker Desktop](https://www.docker.com/products/docker-desktop/) (or Docker Engine with the Compose plugin on Linux).

```bash
cp backend/.env.example backend/.env      # optional settings
# the answer model runs outside Docker: see "The answer model"
docker compose up --build                 # first build ~10-20 min; open http://localhost:3000
```

The backend image has Tesseract (English, Hindi, Marathi), LibreOffice with Devanagari fonts, and CPU-only PyTorch. On first start it downloads the models (about 5 GB: E5, the reranker, IndicLID, IndicXlit, NLLB-200) into the `appdata` volume, so later starts are quick; `/api/health` → `models` shows their progress. Uploads and pages stay in the `appdata` and `pgdata` volumes. `backend/.env` is read when the backend container starts and is never copied into an image (`backend/.dockerignore`). To run a second copy next to a development setup, change the host ports and the project name: `SAKSHYA_DB_PORT=5434 SAKSHYA_BACKEND_PORT=8001 SAKSHYA_FRONTEND_PORT=3001 docker compose -p sakshya-demo up --build`.

### Run it locally

You need **Python 3.11+**, **Node 20+**, **Docker** (for the database) and **Tesseract**.

On Windows on ARM (e.g. Snapdragon laptops) use the x64 build of Python 3.11: some packages (fasttext, CTranslate2) have no Windows-ARM wheels, and x64 Python runs under emulation.

**1. Tesseract** (OCR; type detection works without it):

- Windows: run the [UB Mannheim installer](https://github.com/UB-Mannheim/tesseract/wiki). On the components page, under *Additional language data*, tick **Hindi** and **Marathi**. The backend finds the default install path (`C:\Program Files\Tesseract-OCR\tesseract.exe`) by itself; for another location set `SAKSHYA_TESSERACT_CMD` to the full path of `tesseract.exe`.
- Ubuntu/Debian: `sudo apt install tesseract-ocr tesseract-ocr-hin tesseract-ocr-mar`
- macOS: `brew install tesseract tesseract-lang`

**2. LibreOffice** (optional, for DOCX page citations; not needed on Windows if Microsoft Word is installed): Windows `winget install -e --id TheDocumentFoundation.LibreOffice`, Ubuntu `sudo apt install libreoffice-writer`, macOS `brew install --cask libreoffice`.

**3. The database** (PostgreSQL 16 + pgvector, on port **5433** so it does not clash with a PostgreSQL you may already run on 5432):

```bash
docker compose up -d db
```

**4. Backend and frontend:**

```bash
# Backend (Python 3.11+)
cd backend
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt      # Windows: .venv\Scripts\pip
cp .env.example .env                               # optional: settings (see the file)
.venv/bin/uvicorn app.main:app --port 8000         # Windows: .venv\Scripts\uvicorn

# Frontend (Node 20+), in a second terminal
cd frontend
npm install
npm run dev                                         # open http://localhost:3000
```

The backend creates and upgrades its tables on startup. If the database is not running, the site still detects and OCRs files, and says that documents cannot be stored. The frontend forwards `/api/*` to `BACKEND_URL` (default `http://localhost:8000`). Or run everything with `docker compose up --build`.

Settings are environment variables, listed with their defaults in `backend/.env.example` (copy it to `backend/.env`; variables already set in the shell win). The main ones:

| Variable | Default | What it does |
| --- | --- | --- |
| `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `NVIDIA_API_KEY` | – | Hosted answer providers, used only with `SAKSHYA_LLM_PROVIDER=auto` or a provider's name; tried in `SAKSHYA_LLM_ORDER` (default `groq,openrouter,nvidia`) |
| `SAKSHYA_GROQ_MODEL`, `SAKSHYA_OPENROUTER_MODEL`, `SAKSHYA_NVIDIA_MODEL` | `openai/gpt-oss-120b`; NVIDIA: `nvidia/nemotron-3-ultra-550b-a55b` | The model on each provider (`python -m app.llm models` lists them) |
| `ANTHROPIC_API_KEY`, `SAKSHYA_LLM_MODEL` | –, `claude-opus-5-5` | The Claude provider (`SAKSHYA_LLM_PROVIDER=anthropic`) |
| `SAKSHYA_LOCAL_LLM`, `SAKSHYA_LOCAL_URL`, `SAKSHYA_LOCAL_TIMEOUT` | `on`, `http://127.0.0.1:8081/v1`, `240` | The model on this computer |
| `SAKSHYA_REWRITE` | `on` | `off`: loose questions are reworded with local steps only |
| `SAKSHYA_LLM_PROVIDER` | `local` | `auto`, `chain`, `local`, `groq`, `openrouter`, `nvidia` or `anthropic` |
| `HF_TOKEN` | – | Lets the translator use IndicTrans2 (gated) instead of NLLB-200 |
| `SAKSHYA_DATABASE_URL` | `postgresql+psycopg://sakshya:sakshya@localhost:5433/sakshya` | PostgreSQL 16 + pgvector |
| `SAKSHYA_DATA_DIR`, `SAKSHYA_MODEL_DIR` | `<repo>/data`, `<data>/models` | Uploads and downloaded models |
| `SAKSHYA_GATE_TAU`, `SAKSHYA_TOP_K`, `SAKSHYA_TOP_N` | `0.15`, `40`, `6` | Evidence gate, candidates reranked, passages sent to the answer model |
| `SAKSHYA_ROUTER` | `learned` | `learned`, `rules`, or `hybrid` to use the hybrid route for every question |
| `SAKSHYA_GATE` | `fixed` | `fixed` (the threshold above) or `learned` |
| `SAKSHYA_DOUBT` | `on` | Mark sentences that the cited page may not support. `off` saves about 1.1 GB of memory and 2 s per answer |
| `SAKSHYA_TEXT_CHECK` | `on` | Compare Devanagari text layers with OCR of one page |
| `SAKSHYA_MAX_FILE_MB` | `200` | Upload limit (set it for the frontend too) |
| `SAKSHYA_OCR_LANGS`, `SAKSHYA_OCR_WORKERS`, `SAKSHYA_TESSERACT_CMD` | `mar+hin+eng`, `4`, found automatically | OCR |
| `SAKSHYA_LIBREOFFICE_CMD` | found automatically | DOCX → PDF |

**Tests:** `cd backend && .venv/bin/python -m pytest -q`. They use a throwaway SQLite database, so they need no server. To run them against PostgreSQL, create an empty database whose name ends in `_test` and set `SAKSHYA_TEST_DATABASE_URL`, e.g. `postgresql+psycopg://sakshya:sakshya@localhost:5433/sakshya_test`.

**Upload limit:** 200 MB per file by default. To change it, set `SAKSHYA_MAX_FILE_MB` in **both** terminals before starting the backend and the frontend, because the frontend's forwarding limit uses the same value:

```powershell
$env:SAKSHYA_MAX_FILE_MB=500     # Windows PowerShell; on macOS/Linux: export SAKSHYA_MAX_FILE_MB=500
```

**Testing with a PDF over the limit:** cut a few pages out first:

```bash
cd backend
.venv/bin/python tools/sample_pages.py big.pdf                    # first 3, middle 2 and last 2 pages
.venv/bin/python tools/sample_pages.py big.pdf --pages 1-3,120    # or choose pages
```

### The answer model

Sakshya writes its answers with an open model on the laptop, so nothing leaves the machine (plan §7.3):

1. Put a [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) build for your machine in `data/models/llama.cpp/` and a GGUF model in `data/models/llm/`. We use **Gemma 4 E4B** Instruct, 4-bit ([`gemma-4-E4B-it-Q4_K_M.gguf`](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF), 5.0 GB, Apache-2.0). Both folders are gitignored.
2. Start it from `backend/` with `.venv/bin/python -m app.llm serve` (port 8081, this computer only). On Windows, `start.bat` starts it.

If the folder holds several models, E4B is used. `SAKSHYA_LOCAL_GGUF=E2B` picks the one whose file name contains "E2B".

**Why E4B:** it refuses best when the document does not hold the answer. On 10 unanswerable development questions, each asked in two wordings, it declined 15 of 20 times and the smaller Gemma 4 E2B 6 of 20. The two are close on answerable questions (74 and 71 of 106 fully right). E4B needs about 6.3 GB of RAM on top of the app and about 10 s to write an answer; E2B needs 3.2 GB and 4 s, so choose E2B on a laptop with little free memory. Close other programs on a 16 GB laptop. The ask bar says which model writes the answers and whether anything is sent out. The full comparison is in [docs/results/local-models.md](docs/results/local-models.md).

### Final checks

| Check of the finished app, everything on the laptop | Result |
| --- | --- |
| Uploads: typed and scanned, English, Hindi and Marathi, Word, photo | 8 of 8 |
| Complete path with the app's outside access blocked | 8 of 9 (one Roman-letters question refused) |
| Language of the question | 60 of 60 |
| Right page cited, of 98 answers to test questions | 90.8% |
| Unanswerable test questions end in "Not found" | 22 of 22 |

Two of these passed after one repair. **A right page is not yet a right answer:** 75 of the 98 answers were right, 9 partly right and 14 wrong when an AI assistant compared them with the reference answers, so open the cited page. Method and limits: [docs/results/final-checks.md](docs/results/final-checks.md).

## Research questions

1. Which retrieval strategy (direct multilingual, translation-based, hybrid dense + BM25) gives the best quality and cost for each language and document type?
2. Does hybrid retrieval with cross-encoder reranking improve page-cited answer faithfulness?
3. Can evidence-sufficiency checks reduce unsupported answers without unacceptable latency?
4. How consistently does the system answer in the requested language?

## Stack

FastAPI, Next.js, PostgreSQL + pgvector (HNSW), multilingual-E5, BM25 (IndicNLP tokens + character n-grams), a pretrained multilingual cross-encoder reranker, Tesseract OCR (hin, mar, eng), AI4Bharat IndicLID / IndicXlit / IndicTrans2, Gemma 4 E4B as the local answer model, and a multilingual NLI model that marks doubtful sentences. See `docs/Review2_Plan.md` for details.
