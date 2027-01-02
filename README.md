# Sakshya

Ask questions about your own English, Hindi and Marathi documents, including old scans, and see the page behind every answer. If the documents do not hold the answer, Sakshya says so instead of guessing.

- **Add** PDFs, Word files (.docx) or images of pages.
- **Ask** in your own words: English, हिंदी, मराठी, or Hindi and Marathi in English letters.
- **Check** the answer: every sentence links to its page, with the passage highlighted.
- **Private:** documents, questions and answers stay on your computer.

AI-written answers can be wrong even when the page is right. Check important figures on the cited page.

B.E. final year project, Department of Artificial Intelligence & Data Science, MMCOE Pune (SPPU).
**Team:** Tanmay Gosavi, Kush Honkalse · **Guide:** Mr. Rishikesh C. Yeolekar

## Start it

On Windows, once it is installed (below), double-click `start.bat`. The browser opens by itself. `stop.bat` shuts everything down. The first question after a start takes up to a minute while the models load.

### Run it with Docker (Windows, macOS or Linux)

You need only [Docker Desktop](https://www.docker.com/products/docker-desktop/) (or Docker Engine with the Compose plugin on Linux).

```bash
cp backend/.env.example backend/.env      # optional settings
# the answer model runs outside Docker: see "The answer model"
docker compose up --build                 # first build ~10-20 min; open http://localhost:3000
```

The backend image has Tesseract (English, Hindi, Marathi), LibreOffice with Devanagari fonts, and CPU-only PyTorch. On first start it downloads the models (about 5 GB: E5, the reranker, IndicLID, IndicXlit, NLLB-200) into the `appdata` volume, so later starts are quick; `/api/health` → `models` shows their progress. Uploads and pages stay in the `appdata` and `pgdata` volumes. `backend/.env` is read when the backend container starts and is never copied into an image (`backend/.dockerignore`). To run a second copy next to a development setup, change the host ports and the project name: `SAKSHYA_DB_PORT=5434 SAKSHYA_BACKEND_PORT=8001 SAKSHYA_FRONTEND_PORT=3001 docker compose -p sakshya-demo up --build`.

### Run it locally

**On Windows, follow the step-by-step guide in [docs/setup.md](docs/setup.md), or [docs/update.md](docs/update.md) if an older version is installed.** The rest of this section is for other systems and for details.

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
npm ci
npm run build && npm run start                      # open http://localhost:3000
```

The backend creates and upgrades its tables on startup. The frontend forwards `/api/*` to `BACKEND_URL` (default `http://localhost:8000`). Use `npm run dev` instead when you change the code. Or run everything with `docker compose up --build`.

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
| `SAKSHYA_RESEARCH` | `off` | `on` switches on `/annotate`, the tool for writing test questions (set it for the frontend too) |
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

## The answer model

Sakshya writes its answers with an open model on the laptop, so nothing leaves the machine (plan §7.3):

1. Put a [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) build for your machine in `data/models/llama.cpp/` and a GGUF model in `data/models/llm/`. We use **Gemma 4 E4B** Instruct, 4-bit ([`gemma-4-E4B-it-Q4_K_M.gguf`](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF), 5.0 GB, Apache-2.0). Both folders are gitignored.
2. Start it from `backend/` with `.venv/bin/python -m app.llm serve` (port 8081, this computer only). On Windows, `start.bat` starts it.

If the folder holds several models, E4B is used. `SAKSHYA_LOCAL_GGUF=E2B` picks the one whose file name contains "E2B".

**Why E4B:** it refuses best when the document does not hold the answer. On 10 unanswerable development questions, each asked in two wordings, it declined 15 of 20 times and the smaller Gemma 4 E2B 6 of 20. The two are close on answerable questions (74 and 71 of 106 fully right). E4B needs about 6.3 GB of RAM on top of the app and about 10 s to write an answer; E2B needs 3.2 GB and 4 s, so choose E2B on a laptop with little free memory. Close other programs on a 16 GB laptop. The ask bar says which model writes the answers and whether anything is sent out. The full comparison is in [docs/results/local-models.md](docs/results/local-models.md).

## How well it works

| Check of the finished app, everything on the laptop | Result |
| --- | --- |
| Uploads: typed and scanned, English, Hindi and Marathi, Word, photo | 8 of 8 |
| Complete path with the app's outside access blocked | 8 of 9 (one Roman-letters question refused) |
| Language of the question | 60 of 60 |
| Right page cited, of 98 answers to test questions | 90.8% |
| Unanswerable test questions end in "Not found" | 22 of 22 |

Two of these passed after one repair. **A right page is not yet a right answer:** 75 of the 98 answers were right, 9 partly right and 14 wrong when an AI assistant compared them with the reference answers, so open the cited page. Method and limits: [docs/results/final-checks.md](docs/results/final-checks.md).

## Contents

| Path | What it is |
| --- | --- |
| `backend/`, `frontend/` | The app: FastAPI service, Next.js site |
| [docs/technical.md](docs/technical.md) | How it works, the evaluation commands and the API |
| [docs/demo.md](docs/demo.md) | A demo script with real questions, answers and timings |
| [docs/results/](docs/results/) | Every measured result, with the command that produced it |
| `docs/submission/` | Project report (certificate page unsigned), synopsis, paper draft, final review presentation |
| [docs/Review2_Plan.md](docs/Review2_Plan.md), `docs/sakshya.html` | The project plan with its decision log, and the design |
| `docs/archive/` | Earlier documents, kept for reference. The plan supersedes them |
| `backend/bench/` | Sakshya-Bench: the questions, splits and document list |
| `notebooks/t4_speed.ipynb` | Speed test for a free Colab GPU (not run yet) |

## Research questions

1. Which retrieval strategy (direct multilingual, translation-based, hybrid dense + BM25) gives the best quality and cost for each language and document type?
2. Does hybrid retrieval with cross-encoder reranking improve page-cited answer faithfulness?
3. Can evidence-sufficiency checks reduce unsupported answers without unacceptable latency?
4. How consistently does the system answer in the requested language?

## Stack

FastAPI, Next.js, PostgreSQL + pgvector (HNSW), multilingual-E5, BM25 (IndicNLP tokens + character n-grams), a pretrained multilingual cross-encoder reranker, Tesseract OCR (hin, mar, eng), AI4Bharat IndicLID / IndicXlit / IndicTrans2, Gemma 4 E4B as the local answer model, and a multilingual NLI model that marks doubtful sentences. See [docs/technical.md](docs/technical.md) for details.
