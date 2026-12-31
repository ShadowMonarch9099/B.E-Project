"""The page where a person checks the questions marked `for_people` (docs/annotation_guideline.md).

    python -m app.bench check      # opens http://127.0.0.1:8100

It needs the fetched documents, but no database, model or web app. Every decision is added to
bench/human_checks.jsonl at once; the last line for a question and a checker is the one that counts.
"""

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import pymupdf
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import manifest as man

BENCH = man.MANIFEST.parent
QUESTIONS = BENCH / "questions.jsonl"
BOXES = BENCH / "people_boxes.json"
CHECKS = BENCH / "human_checks.jsonl"
SCALE = 2.0  # page picture, pixels per PDF point
_pdf = threading.Lock()  # MuPDF is not thread-safe

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


class Check(BaseModel):
    id: str
    checker: str = Field(..., min_length=1, max_length=64)
    verdict: Literal["right", "fix", "drop"]
    note: str = Field("", max_length=2000)


def _lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]


def questions() -> list[dict]:
    return [q for q in _lines(QUESTIONS) if q.get("for_people")]


def latest(checker: str) -> dict:
    return {c["id"]: c for c in _lines(CHECKS) if c["checker"] == checker}


def _file(document: str) -> Path:
    if document not in {q["document"] for q in questions()}:
        raise HTTPException(404, "No such document.")
    path = man.DOCS_DIR / f"{document}.pdf"
    if not path.exists():
        raise HTTPException(404, "This document is not on this computer. Run: python -m app.bench fetch")
    return path


@app.get("/")
def home() -> FileResponse:
    return FileResponse(Path(__file__).with_name("people.html"), media_type="text/html")


@app.get("/questions")
def list_questions(checker: str = "") -> list[dict]:
    done = latest(checker.strip())
    out = []
    for q in questions():
        gold = q.get("gold") or {}
        with _pdf, pymupdf.open(_file(q["document"])) as pdf:
            pages = pdf.page_count
        out.append({"id": q["id"], "question": q["question"], "slice": q["slice"], "document": q["document"],
                    "pages": pages, "answer": q.get("answer"), "page": gold.get("page"), "span": gold.get("span"),
                    "needs_document": q.get("needs_document", False), "check": done.get(q["id"])})
    return out


@app.get("/page/{document}/{number}")
def page(document: str, number: int, question: str = "") -> Response:
    path = _file(document)
    q = next((q for q in questions() if q["id"] == question and q["document"] == document), None)
    with _pdf, pymupdf.open(path) as pdf:
        if not 1 <= number <= pdf.page_count:
            raise HTTPException(404, "No such page.")
        p = pdf[number - 1]
        if q and (q.get("gold") or {}).get("page") == number:
            for box in json.loads(BOXES.read_text(encoding="utf8")).get(question, []):
                # boxes are as the page is seen; drawing needs the unrotated page
                p.draw_rect(pymupdf.Rect(box) * p.derotation_matrix, color=None, fill=(1, 0.85, 0.2), fill_opacity=0.4)
        png = p.get_pixmap(matrix=pymupdf.Matrix(SCALE, SCALE)).tobytes("png")
    return Response(png, media_type="image/png")


@app.get("/file/{document}")
def file(document: str) -> FileResponse:
    return FileResponse(_file(document), media_type="application/pdf")


@app.post("/check")
def check(body: Check) -> dict:
    checker, note = body.checker.strip(), body.note.strip()
    if not checker:
        raise HTTPException(422, "Enter your name first.")
    if body.id not in {q["id"] for q in questions()}:
        raise HTTPException(404, "No such question.")
    if body.verdict != "right" and not note:
        raise HTTPException(422, "Write what is wrong first.")
    row = {"id": body.id, "checker": checker, "verdict": body.verdict, "note": note,
           "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with CHECKS.open("a", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def serve(port: int = 8100, open_page: bool = True) -> None:
    import webbrowser

    import uvicorn

    if open_page:
        threading.Timer(1.5, webbrowser.open, [f"http://127.0.0.1:{port}"]).start()
    print(f"Checking page: http://127.0.0.1:{port}  (close this window when you are done)")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
