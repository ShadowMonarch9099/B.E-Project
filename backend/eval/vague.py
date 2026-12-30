"""Loosely worded questions, before and after query understanding (decision log, 2026-12-30).

    python -m eval vague --yes      # calls the answer model; without --yes only the "before" side runs

before  the earlier flow: search the question exactly as typed, then the evidence gate.
after   the app's real path (app/answer/service.py): find(), the answer model, the citation check.

The questions (eval/pilot/vague.jsonl) are a PILOT written by an AI assistant from the page texts,
with gold pages it checked against those texts. No person has verified them and the same assistant
wrote the feature, so they show whether it works, not how accurate Sakshya is.

"reached" = the gate let the question through with a gold page among the passages sent.
"cited"   = an answer was shown and it cites a gold page. Whether its wording is right needs a reader:
every answer is in the result file.
"""

import asyncio
import json
import time
from collections import Counter
from pathlib import Path

from sqlalchemy import select

from app.db import Conversation, Document, Message, session_scope

PILOT = Path(__file__).resolve().parent / "pilot" / "vague.jsonl"
KINDS = ("overview", "vague", "followup", "specific", "unanswerable")


def load(path: str | None = None) -> list[dict]:
    lines = Path(path or PILOT).read_text(encoding="utf8").splitlines()
    return [json.loads(x) for x in lines if x.strip()]


def _doc_ids() -> dict[str, str]:
    with session_scope() as s:
        rows = s.execute(select(Document.filename, Document.id).where(Document.status == "indexed")).all()
    return {Path(name).stem: doc_id for name, doc_id in rows}


def before(q: dict, doc_id: str) -> dict:
    from app.retrieval.hybrid import retrieve

    r = retrieve(q["question"], [doc_id])
    pages = {r.chunks[c.chunk_id].page_no for c in r.top}
    hit = bool(pages & set(q["gold_pages"]))
    return {"passed": r.gate.passed, "score": round(r.gate.score, 4), "gold_in_passages": hit,
            "reached": r.gate.passed and hit}


async def _after(q: dict, doc_id: str) -> dict:
    from app.answer.service import ask

    with session_scope() as s:
        conv = Conversation(doc_id=doc_id, title="[eval] " + q["question"][:100])
        s.add(conv)
        s.flush()
        conv_id = conv.id
        for e in q["earlier"]:
            s.add(Message(conversation_id=conv_id, role="user", content=e, status="complete", payload={}))
    t0, view, msg = time.perf_counter(), {}, {}
    async for kind, data in ask(conv_id, q["question"]):
        if kind == "retrieval":
            view = data
        elif kind == "answer":
            msg = data
    p = msg.get("payload") or {}
    cited = sorted({c["page_no"] for x in p.get("sentences") or [] for c in x["citations"]})
    gold = set(q["gold_pages"])
    pages = {t["page_no"] for t in view.get("top") or []}
    answered = p.get("kind") == "answer" and bool(p.get("sentences"))
    return {"passed": bool((view.get("gate") or {}).get("passed")), "score": (view.get("gate") or {}).get("score"),
            "reached": bool((view.get("gate") or {}).get("passed")) and bool(pages & gold),
            "answered": answered, "cited_pages": cited, "cited": answered and bool(set(cited) & gold),
            "error": p.get("code") if p.get("kind") == "error" else None, "answer": msg.get("content"),
            "understanding": view.get("understanding"), "model": p.get("model"),
            "seconds": round(time.perf_counter() - t0, 1)}


def run(questions: list[dict], call_model: bool, pause: float = 0.0, compare: bool = True,
        save=None, progress=print) -> list[dict]:
    """compare=False skips the "before" side, whose reranker scores would be cached for the "after"
    side: only then are the seconds what a user would wait."""
    docs, rows = _doc_ids(), []

    async def go() -> None:
        for i, q in enumerate(questions, 1):
            doc_id = docs.get(q["doc"])
            row = dict(q)
            if doc_id is None:
                row["skipped"] = "its document is not indexed"
                rows.append(row)
                continue
            row["before"] = before(q, doc_id) if compare else None
            if call_model:
                row["after"] = await _after(q, doc_id)
                if row["after"]["error"]:  # free tiers limit requests per minute: wait once, try again
                    await asyncio.sleep(30)
                    row["after"] = await _after(q, doc_id)
                await asyncio.sleep(pause)
            rows.append(row)
            if save:
                save(rows)
            a = row.get("after") or {}
            b = "-" if not compare else "pass" if row["before"]["passed"] else "refuse"
            progress(f"{i:>3}/{len(questions)} {q['id']} {q['kind']:<12} before={b}"
                     f" after={'answered' if a.get('answered') else a.get('error') or ('declined' if a else '-')}"
                     f" gold={'cited' if a.get('cited') else '-'} {a.get('seconds', '')}s  {q['question'][:50]}")

    asyncio.run(go())
    return rows


def summarize(rows: list[dict]) -> dict:
    out = {}
    for kind in KINDS:
        rs = [r for r in rows if r["kind"] == kind and not r.get("skipped")]
        if not rs:
            continue
        s = {"n": len(rs)}
        timed = not any(r["before"] for r in rs)
        if not timed:
            s.update(before_passed=sum(r["before"]["passed"] for r in rs),
                     before_reached=sum(r["before"]["reached"] for r in rs))
        done = [r["after"] for r in rs if r.get("after") and not r["after"]["error"]]
        if done:
            secs = sorted(a["seconds"] for a in done)
            s.update(after_n=len(done), after_passed=sum(a["passed"] for a in done),
                     after_reached=sum(a["reached"] for a in done), after_answered=sum(a["answered"] for a in done),
                     after_cited=sum(a["cited"] for a in done),
                     median_seconds=secs[len(secs) // 2] if timed else None, max_seconds=secs[-1] if timed else None)
        out[kind] = s
    return out


def was(r: dict) -> str:
    b = r.get("before")
    return "-" if not b else f"{'passed' if b['passed'] else 'refused'} ({b['score']:.3f})"


def markdown(meta: dict, rows: list[dict], summary: dict) -> str:
    models = Counter((r.get("after") or {}).get("model") for r in rows if (r.get("after") or {}).get("model"))
    L = ["# Loosely worded questions: before and after query understanding", "",
         "> **PILOT, NOT SAKSHYA-BENCH.** The questions and gold pages were written and checked by an AI assistant, "
         "not verified by a person, and the assistant that wrote them also built the feature. Do not quote these as "
         "Sakshya's accuracy.", "",
         f"- **Command:** `{meta['command']}`", f"- **Commit:** {meta['commit']} · {meta['date']} · {meta['machine']}",
         f"- **Answer models that served:** {', '.join(f'{m} ({n})' for m, n in models.most_common()) or 'none called'}", "",
         "| Question kind | n | Before: passed the gate | Before: gold page reached the model | After: gold page reached "
         "the model | After: answered | After: answer cites a gold page | Median seconds |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for kind, s in summary.items():
        na = kind == "unanswerable"
        L.append(f"| {kind} | {s['n']} | {s.get('before_passed', '-')} | {'n/a' if na else s.get('before_reached', '-')} | "
                 f"{'n/a' if na else s.get('after_reached', '-')} | {s.get('after_answered', '-')} | "
                 f"{'n/a' if na else s.get('after_cited', '-')} | {s.get('median_seconds') or 'not measured'} |")
    L += ["", "For *unanswerable* questions the right outcome is no answer, so lower is better in every column.", "",
          "| id | document | question | before | after | cited pages (gold) | answer, or why there is none |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        if r.get("skipped"):
            continue
        a = r.get("after") or {}
        text = " ".join((a.get("answer") or a.get("error") or "").split()).replace("|", "/")
        L.append(f"| {r['id']} | {r['doc']} | {r['question']} | {was(r)} | {'answered' if a.get('answered') else 'no answer' if a else '-'} | "
                 f"{', '.join(map(str, a.get('cited_pages') or [])) or '-'} ({', '.join(map(str, r['gold_pages'][:4])) or 'none'}"
                 f"{'…' if len(r['gold_pages']) > 4 else ''}) | {text[:300]} |")
    return "\n".join(L) + "\n"
