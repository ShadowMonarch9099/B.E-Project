"""Draft Sakshya-Bench questions with a language model (plan section 8.2: "an LLM may draft").

    python tools/bench_draft.py draft out.jsonl --total 440   # questions with a page and a quoted span
    python tools/bench_draft.py second out.jsonl --all        # a different model finds page and span again
    python tools/bench_draft.py finish out.jsonl drop.txt     # -> bench/questions.jsonl, status "ai_checked"

Each question is written from one page, and must quote its evidence word for word; a question whose
quote is not found on the page is thrown away. `second` shows another model the question and the
document (never the first answer). Nothing here is human annotation: rows carry status "draft" and
the names of the models. Only public benchmark documents are sent. Both commands resume.
"""

import argparse
import asyncio
import difflib
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import openai  # noqa: E402
from sqlalchemy import select  # noqa: E402

from app import config  # noqa: E402,F401  (loads backend/.env)
from app.bench import manifest as man  # noqa: E402
from app.db import Document, Page, init_db, session_scope  # noqa: E402

DRAFTER = os.environ.get("SAKSHYA_DRAFT_MODEL", "openai/gpt-oss-120b")
SECOND = os.environ.get("SAKSHYA_SECOND_MODEL", "deepseek/deepseek-v4.1-flash")
LANG = {"en": "English", "hi": "Hindi in Devanagari", "mr": "Marathi in Devanagari",
        "rom_hi": "Hinglish: Hindi typed in Roman letters, the way people text",
        "rom_mr": "Marathi typed in Roman letters, the way people text"}
STYLES = ["a full, precise question", "a short everyday question", "a few words, as typed into a search box",
          "a question that uses different words from the page"]

PROMPT = """Below is page {page} of a public document ("{title}").

Write {n} question(s) that a member of the public or an office clerk could really ask about this document, \
each answered by this page alone. Specifications, in order:
{specs}

Rules:
- Ask about substance (amounts, dates, conditions, duties, names of offices, steps). Not about page layout, \
file numbers alone, signatures or phone numbers. Do not ask about a private person's personal details.
- The question must make sense without seeing the page. Never write "this page" or "according to the text".
- Do not copy the page's wording. It must have one clear answer, stated on this page.
- "evidence" is copied character for character from the page, 5 to 40 words, and by itself supports the answer.
- "answer" is one short English sentence.
- If the page is too garbled or has nothing worth asking, return an empty list.

Return only JSON: {{"questions": [{{"question": "...", "evidence": "...", "answer": "..."}}]}}

PAGE TEXT:
{text}"""

UNANSWERABLE = """Below are extracts of a public document ("{title}").

Write {n} question(s) in {lang} that someone could easily expect this document to answer, because the topic is \
close, but which the document does NOT answer. Ask for a specific missing fact (an amount, date, rule, contact or \
condition). Nothing about private persons. The question must make sense on its own.

Return only JSON: {{"questions": [{{"question": "...", "why_missing": "..."}}]}}

EXTRACTS:
{text}"""

SECOND_PROMPT = """You are annotating evidence. Below is a document, page by page, then a question.
Find the ONE page that best answers the question and copy the shortest passage from it that supports the answer, \
character for character. If no page answers it, use page 0 and an empty evidence.

Return only JSON: {{"page": 3, "evidence": "..."}}

{text}

QUESTION: {question}"""


def client() -> openai.AsyncOpenAI:
    return openai.AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"],
                              timeout=120, max_retries=3)


async def ask(c, model: str, prompt: str, max_tokens: int = 6000) -> dict:
    for attempt in range(3):
        extra = {"reasoning": {"effort": "low"}} if "gpt-oss" in model else {}
        r = await c.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                            max_tokens=max_tokens, temperature=0.4, extra_body=extra)
        text = (r.choices[0].message.content or "") if r.choices else ""
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0), strict=False)
            except json.JSONDecodeError:
                pass
        await asyncio.sleep(1 + attempt)
    return {}


def locate(page_text: str, quote: str) -> tuple[int, int] | None:
    """Offsets of the quote on the page, ignoring white space; near-misses of 90% or more are accepted."""
    keep = [i for i, ch in enumerate(page_text) if not ch.isspace()]
    flat, want = "".join(page_text[i] for i in keep), re.sub(r"\s+", "", quote or "")
    if len(want) < 8 or not flat:
        return None
    at = flat.find(want)
    size = len(want)
    if at < 0:
        m = difflib.SequenceMatcher(None, flat, want, autojunk=False)
        blocks = [b for b in m.get_matching_blocks() if b.size >= 4]
        if not blocks or sum(b.size for b in blocks) < 0.9 * len(want):
            return None
        at, size = blocks[0].a, blocks[-1].a + blocks[-1].size - blocks[0].a
        if size > 1.3 * len(want):
            return None
    return keep[at], keep[at + size - 1] + 1


def usable(p) -> bool:
    text = p.text_raw or ""
    letters = sum(ch.isalpha() or "\u0900" <= ch <= "\u097f" for ch in text)
    return len(text.split()) >= 70 and letters >= 0.6 * len(re.sub(r"\s", "", text)) and (p.ocr_conf if p.ocr_conf is not None else 1.0) >= 0.65


def load_docs() -> list[dict]:
    out = []
    with session_scope() as s:
        for d in man.load()["documents"]:
            doc = s.scalar(select(Document).where(Document.sha256 == d.get("sha256", "")))
            if doc is None or doc.status != "indexed":
                continue
            pages = [p for p in s.scalars(select(Page).where(Page.doc_id == doc.id).order_by(Page.page_no))]
            out.append({"id": d["id"], "title": d["title"], "lang": (d.get("languages") or ["en"])[0],
                        "all": {p.page_no: p.text_raw or "" for p in pages},
                        "pages": [p.page_no for p in pages if usable(p)]})
    return [d for d in out if d["pages"]]


def plan(docs: list[dict], total: int, seed: int = 7) -> list[dict]:
    """Which question to write from which page: 40/30/15/15 by slice, spread over documents and pages."""
    rng = random.Random(seed)
    weight = {d["id"]: min(9.0, 2.5 + len(d["pages"]) ** 0.5) for d in docs}
    scale = total * 0.85 / sum(weight.values())
    jobs, counter = [], 0
    for d in docs:
        n = max(1, round(weight[d["id"]] * scale))
        pages = d["pages"][:]
        rng.shuffle(pages)
        for i in range(n):
            r = (counter * 0.6180339887) % 1.0  # an even spread of slices over the whole set
            counter += 1
            own = d["lang"] if d["lang"] in ("en", "hi", "mr") else "en"
            if r < 0.47:
                slice_, lang = "same_language", own
            elif r < 0.823:
                slice_, lang = "cross_language", {"en": ["hi", "mr"], "hi": ["en", "mr"], "mr": ["en", "en", "hi"]}[own][
                    i % (3 if own == "mr" else 2)]
            else:
                slice_, lang = "romanized", {"en": ["rom_hi", "rom_mr"][i % 2], "hi": "rom_hi", "mr": "rom_mr"}[own]
            jobs.append({"doc": d["id"], "page": pages[i % len(pages)], "slice": slice_, "want": lang,
                         "style": STYLES[counter % len(STYLES)]})
    return jobs


def qid(*parts) -> str:
    return "q" + hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:10]


async def draft(args) -> None:
    docs = {d["id"]: d for d in load_docs()}
    out = Path(args.out)
    done = {json.loads(line)["job"] for line in out.read_text(encoding="utf8").splitlines()} if out.exists() else set()
    groups: dict[tuple, list] = {}
    for job in plan(list(docs.values()), args.total):
        groups.setdefault((job["doc"], job["page"]), []).append(job)
    c, gate, f = client(), asyncio.Semaphore(args.parallel), out.open("a", encoding="utf8")
    kept = [0, 0]

    def write(row):
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()

    async def one(doc_id, page, jobs):
        name = f"{doc_id}#{page}"
        if name in done:
            return
        d = docs[doc_id]
        async with gate:
            specs = "\n".join(f"{i}. in {LANG[j['want']]}; {j['style']}" for i, j in enumerate(jobs, 1))
            res = await ask(c, args.model, PROMPT.format(page=page, title=d["title"], n=len(jobs), specs=specs,
                                                         text=d["all"][page][:7000]))
        for j, q in zip(jobs, res.get("questions") or []):
            span = locate(d["all"][page], str(q.get("evidence") or ""))
            kept[0 if span else 1] += 1
            if span:
                write({"job": name, "id": qid(name, q["question"]), "question": q["question"].strip(), "slice": j["slice"],
                       "want": j["want"], "answerable": True, "doc": doc_id, "page": page, "span_start": span[0],
                       "span_end": span[1], "span": d["all"][page][span[0]:span[1]], "answer": q.get("answer"),
                       "drafted_by": args.model, "status": "draft"})

    async def missing(doc_id, n, lang):
        name = f"{doc_id}#none"
        if name in done:
            return
        d = docs[doc_id]
        text = "\n\n".join(f"[page {p}] {t[:1500]}" for p, t in list(d["all"].items())[:14])
        async with gate:
            res = await ask(c, args.model, UNANSWERABLE.format(title=d["title"], n=n, lang=LANG[lang], text=text[:16000]))
        for q in (res.get("questions") or [])[:n]:
            write({"job": name, "id": qid(name, q["question"]), "question": q["question"].strip(), "slice": "unanswerable",
                   "want": lang, "answerable": False, "doc": doc_id, "page": None, "why_missing": q.get("why_missing"),
                   "drafted_by": args.model, "status": "draft"})

    n_missing = round(args.total * 0.15)
    ids = sorted(docs, key=lambda i: hashlib.sha256(i.encode()).hexdigest())
    share = [n_missing // len(ids) + (i < n_missing % len(ids)) for i in range(len(ids))]
    langs = ["en", "own", "rom", "own"]
    tasks = [one(*key, jobs) for key, jobs in groups.items()]
    for i, (doc_id, n) in enumerate(zip(ids, share)):
        own = docs[doc_id]["lang"] if docs[doc_id]["lang"] in ("en", "hi", "mr") else "en"
        pick = langs[i % 4]
        lang = own if pick == "own" else {"en": "rom_hi", "hi": "rom_hi", "mr": "rom_mr"}[own] if pick == "rom" else "en"
        if n:
            tasks.append(missing(doc_id, n, lang))
    results = await asyncio.gather(*tasks, return_exceptions=True)
    errors = [r for r in results if isinstance(r, Exception)]
    print(f"kept {kept[0]}, quote not found {kept[1]}, failed calls {len(errors)} {set(type(e).__name__ for e in errors)}")


async def second(args) -> None:
    path = Path(args.out)
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    docs = {d["id"]: d for d in load_docs()}
    c, gate = client(), asyncio.Semaphore(args.parallel)
    from app.bench.store import needs_second

    async def one(row):
        if row.get("second") or not (args.all or needs_second(row["id"])):
            return
        d = docs[row["doc"]]
        items = list(d["all"].items())
        if sum(len(t) for _, t in items) > args.max_chars:  # long file: a window that holds the page, at random
            rng = random.Random(row["id"])
            size = max(1, args.max_chars // 3000)
            centre = [p for p, _ in items].index(row["page"]) if row["page"] else rng.randrange(len(items))
            start = max(0, min(len(items) - size, centre - rng.randrange(size)))
            items = items[start:start + size]
        text = "\n\n".join(f"=== PAGE {p} ===\n{t}" for p, t in items)
        async with gate:
            res = await ask(c, args.model, SECOND_PROMPT.format(text=text, question=row["question"]), 1500)
        if "page" not in res:
            return
        page = int(res["page"] or 0)
        span = locate(d["all"].get(page, ""), str(res.get("evidence") or "")) if page else None
        row["second"] = {"by": args.model, "page": page or None, "pages_shown": len(items),
                         "span_start": span and span[0], "span_end": span and span[1],
                         "span": d["all"][page][span[0]:span[1]] if span else None}

    results = await asyncio.gather(*(one(r) for r in rows), return_exceptions=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")
    have = [r for r in rows if r.get("second")]
    same = sum(r["second"]["page"] == r["page"] for r in have)
    print(f"second annotation on {len(have)}, same page {same}, errors {[repr(e)[:90] for e in results if e][:3]}")


def finish(args) -> None:
    """Keep the questions that survived the checks and write the benchmark file in the export format
    of `app.bench export`. Dropped: ids listed in the drop file (the reviewer's reading), duplicates,
    and questions the second model could not place on any page (or could answer, if unanswerable)."""
    from collections import Counter

    from app.bench.metrics import agreement
    from app.bench.store import needs_second
    from app.ingest.normalize import script_of

    rows = [json.loads(line) for line in Path(args.out).read_text(encoding="utf8").splitlines()]
    drop = {w.split()[0] for w in Path(args.drop).read_text(encoding="utf8").splitlines() if w.strip()} \
        if Path(args.drop).exists() else set()
    docs = {d["id"]: d for d in man.load()["documents"]}
    why, seen, out, pairs = Counter(), set(), [], []
    for r in rows:
        key = re.sub(r"\W+", " ", r["question"].lower()).strip()
        s2 = r.get("second")
        if s2:  # agreement is measured before anything is dropped because of it
            pairs.append(({"doc": r["doc"] if r["page"] else None, "page": r["page"], "span_text": r.get("span")},
                          {"doc": r["doc"] if s2["page"] else None, "page": s2["page"], "span_text": s2.get("span")}))
        reason = ("reviewer" if r["id"] in drop else "duplicate" if (r["doc"], key) in seen else
                  "no second annotation" if not s2 else
                  "second model found no answer" if r["answerable"] and not s2["page"] else
                  "second model found an answer" if not r["answerable"] and s2["page"] else None)
        if reason:
            why[reason] += 1
            continue
        seen.add((r["doc"], key))
        d = docs[r["doc"]]
        lang = {"rom_hi": "hi", "rom_mr": "mr"}.get(r["want"], r["want"])
        slice_ = r["slice"]
        if slice_ in ("same_language", "cross_language"):  # by the document's languages as indexed
            slice_ = "same_language" if lang in (d.get("languages") or [])[:1] else "cross_language"

        def gold(page, start, end, span, by):
            return {"document": r["doc"], "sha256": d["sha256"], "filename": f"{r['doc']}.pdf", "page": page,
                    "span": span, "span_start": start, "span_end": end, "annotator": by}

        out.append({"id": r["id"], "question": r["question"], "slice": slice_, "lang": lang,
                    "script": "latin" if r["want"].startswith("rom") else script_of(r["question"]),
                    "answerable": r["answerable"], "status": "ai_checked", "split": d.get("split"), "document": r["doc"],
                    "sha256": d["sha256"], "answer": r.get("answer"),
                    "gold": gold(r["page"], r["span_start"], r["span_end"], r["span"], r["drafted_by"]) if r["page"] else None,
                    "second": gold(s2["page"], s2["span_start"], s2["span_end"], s2["span"], s2["by"])
                    if s2["page"] else None,
                    "created_by": r["drafted_by"], "for_people": needs_second(r["id"])})
    path = config.BACKEND_DIR / "bench" / "questions.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf8")
    facts = {"written": len(out), "dropped": dict(why), "by_slice": dict(Counter(r["slice"] for r in out)),
             "by_lang": dict(Counter(r["lang"] + ("-latn" if r["script"] == "latin" and r["lang"] != "en" else "") for r in out)),
             "by_split": dict(Counter(r["split"] for r in out)), "documents": len({r["document"] for r in out}),
             "agreement_between_two_models": agreement(pairs)}
    (path.parent / "questions_facts.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf8")
    print(json.dumps(facts, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, model in (("draft", DRAFTER), ("second", SECOND)):
        p = sub.add_parser(name)
        p.add_argument("out")
        p.add_argument("--model", default=model)
        p.add_argument("--parallel", type=int, default=6)
    p = sub.add_parser("finish")
    p.add_argument("out")
    p.add_argument("drop")
    sub.choices["draft"].add_argument("--total", type=int, default=440)
    sub.choices["second"].add_argument("--all", action="store_true")
    sub.choices["second"].add_argument("--max-chars", type=int, default=60000)
    a = ap.parse_args()
    if not init_db():
        sys.exit("database not reachable")
    if a.cmd == "finish":
        finish(a)
    else:
        asyncio.run({"draft": draft, "second": second}[a.cmd](a))
