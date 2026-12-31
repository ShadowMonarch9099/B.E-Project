"""An AI judge for two things people would otherwise do by hand. Its verdicts are never called human ratings.

    python -m eval judge pages <run.json> [...]    # other pages that also answer a question (pooling)
    python -m eval judge answers <answers.json>    # correctness, relevance and fluency of the answers

`pages`: a question's gold page is one page, but in a whole collection the same fact often stands on
others (the ASHA books exist in English and Hindi, and repeat each other). As in TREC, the pages any
system ranked in its top 5 are pooled without saying which system found them, and the judge says
whether each one answers the question by itself. Verdicts are kept in bench/pages_judged.jsonl.
`answers`: the judge sees the question, the gold evidence and the answer, not the system's name.

The judge (nemotron-3.5-super) wrote none of the questions and none of the answers.
"""

import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

from sqlalchemy import select

from app import config
from app.db import Page, session_scope

from . import data, metrics

MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
JUDGED = config.BACKEND_DIR / "bench" / "pages_judged.jsonl"
DEPTH = 5

PAGES_PROMPT = """Question: {question}
A correct answer: {answer}

Below are {n} pages of public documents. For each, decide whether that page BY ITSELF states the answer to the \
question, for the same thing the question asks about (same scheme, place, project or person). A page on the topic \
that does not state the answer does not count.

{pages}

Return only JSON: {{"pages": [{{"i": 1, "answers": true}}]}} with one entry per page."""

ANSWERS_PROMPT = """You are grading answers of a document question-answering system. For each item you get the \
question, evidence from the document, a reference answer, and the system's answer. Languages may differ: judge meaning.

correct: 2 = right and complete; 1 = partly right, or right with a wrong or missing detail; 0 = wrong.
relevant: true if it addresses what was asked, even if wrong.
fluency: 3 = natural in its language; 2 = understandable with errors; 1 = broken or hard to understand.
why: at most 12 words of English, only when correct is not 2.

{items}

Return only JSON: {{"items": [{{"i": 1, "correct": 2, "relevant": true, "fluency": 3, "why": ""}}]}}"""


def _client():
    sys.path.insert(0, str(config.BACKEND_DIR / "tools"))
    import bench_draft as draft

    return draft, draft.client("nvidia")


def _verdicts() -> dict[tuple, bool]:
    if not JUDGED.exists():
        return {}
    return {(r["id"], r["sha256"], r["page"]): r["answers"]
            for r in map(json.loads, JUDGED.read_text(encoding="utf8").splitlines())}


def with_extra_gold(record: dict, docs: dict[str, dict]) -> set[tuple[str, int]]:
    """Gold pages plus the pooled pages the judge accepted, as (app document id, page)."""
    global _cache
    if _cache is None:
        _cache = {}
        for (qid, sha, page), ok in _verdicts().items():
            if ok:
                _cache.setdefault(qid, []).append((sha, page))
    gold = data.gold_pages(record, docs)
    return gold | {(docs[s]["doc_id"], p) for s, p in _cache.get(record["id"], []) if s in docs}


_cache: dict | None = None


async def _pages(paths: list[str]) -> None:
    draft, client = _client()
    qs = {q["id"]: q for q in map(json.loads, (config.BACKEND_DIR / "bench" / "questions.jsonl").read_text(encoding="utf8").splitlines())}
    sha_of = {d["doc_id"]: sha for sha, d in data.documents().items()}
    done, pool = _verdicts(), {}
    for path in paths:
        for row in json.loads(Path(path).read_text(encoding="utf8"))["questions"]:
            if row.get("skipped") or not row["answerable"]:
                continue
            gold = {tuple(g) for g in row["gold"]}
            for rec in row["systems"].values():
                for p in rec["ranked"][:DEPTH]:
                    if tuple(p) not in gold and (row["id"], sha_of[p[0]], p[1]) not in done:
                        pool.setdefault(row["id"], set()).add(tuple(p))
    with session_scope() as s:
        texts = {(d, n): t for d, n, t in s.execute(select(Page.doc_id, Page.page_no, Page.text_raw)).all()}
    gate = asyncio.Semaphore(3)

    async def one(qid: str, pages: list[tuple]):
        body = "\n\n".join(f"=== PAGE {i} ===\n{(texts.get(p) or '')[:3500]}" for i, p in enumerate(pages, 1))
        async with gate:
            res = await draft.ask(client, MODEL, PAGES_PROMPT.format(question=qs[qid]["question"], answer=qs[qid]["answer"],
                                                                     n=len(pages), pages=body), 1200)
        with JUDGED.open("a", encoding="utf8") as f:
            for it in res.get("pages") or []:
                n = int(it.get("i") or 0)
                if 1 <= n <= len(pages):
                    f.write(json.dumps({"id": qid, "sha256": sha_of[pages[n - 1][0]], "page": pages[n - 1][1],
                                        "answers": bool(it.get("answers")), "by": MODEL}) + "\n")

    jobs = [(q, sorted(p)[i:i + 8]) for q, p in pool.items() for i in range(0, len(p), 8)]
    res = await asyncio.gather(*(one(*j) for j in jobs), return_exceptions=True)
    v = _verdicts()
    print(f"{len(jobs)} calls; {len(v)} pages judged, {sum(v.values())} also answer; "
          f"errors {[repr(e)[:80] for e in res if e][:3]}")


async def _answers(path: str) -> None:
    draft, client = _client()
    run = json.loads(Path(path).read_text(encoding="utf8"))
    qs = {q["id"]: q for q in map(json.loads, (config.BACKEND_DIR / "bench" / "questions.jsonl").read_text(encoding="utf8").splitlines())}
    qs.update({k + "n": v for k, v in list(qs.items())})  # the same questions reworded (bench/make_natural.py)
    rows = [r for r in run["questions"] if r["answered"] and r["answerable"] and not r.get("judge")]
    gate = asyncio.Semaphore(3)

    async def one(group):
        items = "\n\n".join(f"ITEM {i}\nQuestion: {r['question']}\nEvidence: {qs[r['id']]['gold']['span']}\n"
                            f"Reference: {qs[r['id']]['answer']}\nSystem's answer: {r['answer']}" for i, r in enumerate(group, 1))
        async with gate:
            res = await draft.ask(client, MODEL, ANSWERS_PROMPT.format(items=items), 2500)
        for it in res.get("items") or []:
            n = int(it.get("i") or 0)
            if 1 <= n <= len(group) and it.get("correct") in (0, 1, 2):
                group[n - 1]["judge"] = {k: it.get(k) for k in ("correct", "relevant", "fluency", "why")}

    size, res = 6, []
    for size in (6, 3, 1):  # the judge sometimes returns fewer verdicts than items: ask again for those
        left = [r for r in rows if not r.get("judge")]
        res = await asyncio.gather(*(one(left[i:i + size]) for i in range(0, len(left), size)), return_exceptions=True)
    run["judged_by"], run["judge_summary"] = MODEL, judge_summary(run["questions"])
    Path(path).write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding="utf8")
    print(json.dumps(run["judge_summary"], indent=1, ensure_ascii=False), [repr(e)[:80] for e in res if e][:3])


def judge_summary(rows: list[dict]) -> dict:
    def line(sub: list[dict]) -> dict:
        got = [r["judge"] for r in sub if r.get("judge")]
        asked = [r for r in sub if r["answerable"] and not r.get("error")]
        good = sum(g["correct"] == 2 for g in got)
        return {"answerable_asked": len(asked), "judged": len(got), "correct": good,
                "partly": sum(g["correct"] == 1 for g in got), "wrong": sum(g["correct"] == 0 for g in got),
                "correct_of_answered": good / len(got) if got else None, "correct_of_asked": good / len(asked) if asked else None,
                "fluency": metrics.mean(g["fluency"] for g in got if g.get("fluency"))}

    langs = {f"{r['lang']}{'-latn' if r['slice'] == 'romanized' else ''}" for r in rows}
    un = [r for r in rows if not r["answerable"] and not r.get("error")]
    return {"all": line(rows),
            "by_language": {x: line([r for r in rows if f"{r['lang']}{'-latn' if r['slice'] == 'romanized' else ''}" == x]) for x in sorted(langs)},
            "unanswerable": {"asked": len(un), "refused": sum(not r["answered"] for r in un)},
            "errors": dict(Counter(r["error"] for r in rows if r.get("error")))}


def main(what: str, paths: list[str]) -> None:
    if what == "pages":
        asyncio.run(_pages(paths))
    else:
        for p in paths:
            asyncio.run(_answers(p))
