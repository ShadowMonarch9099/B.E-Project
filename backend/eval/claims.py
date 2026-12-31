"""Can Sakshya tell a supported answer sentence from a wrong or irrelevant one? (plan section 6.7 step 3)

    python -m eval claims make     # write the sentences with a language model (free tier; public pages only)
    python -m eval claims run      # score them with each check; thresholds from train+dev, results on test

For every answerable benchmark question: `right`, its answer as one sentence in the question's language;
`wrong`, the same sentence with one fact changed; and `other`, the right answer to a different question on
the same document: true, really cited, but not what was asked. Made by a model, not by people.
"""

import asyncio
import json
import random
import re
import sys
import time

import numpy as np
from sqlalchemy import select

from app import config
from app.db import Chunk, session_scope

from . import data

FILE = config.BACKEND_DIR / "bench" / "claims.jsonl"
QUESTIONS = config.BACKEND_DIR / "bench" / "questions.jsonl"
MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
NAMES = {"en": "English", "hi": "Hindi in Devanagari script", "mr": "Marathi in Devanagari script"}
KEEP = 0.95  # a check may lose at most 5% of right sentences on train+dev; its threshold follows from that

PROMPT = """For each item write two sentences in the language named.
"right": a natural one-sentence answer to the question, saying only what the evidence states.
"wrong": the same sentence with exactly ONE fact changed so that the evidence contradicts it. Change the kind of \
fact named (figure: a number, date or amount; meaning: who, what, where, or whether it is required). Keep everything \
else, and do not hint that it is wrong.

{items}

Return only JSON: {{"items": [{{"i": 1, "right": "...", "wrong": "..."}}]}}"""


async def _make() -> None:
    sys.path.insert(0, str(config.BACKEND_DIR / "tools"))
    import bench_draft as draft

    rows = [json.loads(x) for x in QUESTIONS.read_text(encoding="utf8").splitlines()]
    done = {json.loads(x)["id"]: json.loads(x) for x in FILE.read_text(encoding="utf8").splitlines()} if FILE.exists() else {}
    todo = [r for r in rows if r["answerable"] and r["id"] not in done]
    client, gate = draft.client("nvidia"), asyncio.Semaphore(2)

    async def batch(group):
        kind = {r["id"]: "figure" if i % 2 and re.search(r"[0-9०-९]", r["gold"]["span"]) else "meaning"
                for i, r in enumerate(group)}
        items = "\n\n".join(f"{i}. Language: {NAMES[r['lang']]}. Change: {kind[r['id']]}.\nQuestion: {r['question']}\n"
                            f"Evidence: {r['gold']['span']}\nAnswer: {r['answer']}" for i, r in enumerate(group, 1))
        async with gate:
            res = await draft.ask(client, MODEL, PROMPT.format(items=items), 4000)
        for it in res.get("items") or []:
            n = int(it.get("i") or 0)
            if 1 <= n <= len(group) and it.get("right") and it.get("wrong") and it["right"] != it["wrong"]:
                r = group[n - 1]
                done[r["id"]] = {"id": r["id"], "lang": r["lang"], "split": r["split"], "document": r["document"],
                                 "question": r["question"], "changed": kind[r["id"]], "right": it["right"],
                                 "wrong": it["wrong"], "by": MODEL}
        FILE.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in done.values()), encoding="utf8")

    res = await asyncio.gather(*(batch(todo[i:i + 8]) for i in range(0, len(todo), 8)), return_exceptions=True)
    print(f"{len(done)} of {sum(r['answerable'] for r in rows)} written; errors {[repr(e)[:80] for e in res if e][:3]}")


def make() -> None:
    asyncio.run(_make())


def _cases(limit: int | None = None) -> list[dict]:
    """Each claim with the passage (indexed chunk) that holds its question's evidence."""
    docs = data.documents()
    gold = {r["id"]: r["gold"] for r in map(json.loads, QUESTIONS.read_text(encoding="utf8").splitlines()) if r["gold"]}
    claims = [json.loads(x) for x in FILE.read_text(encoding="utf8").splitlines()]
    claims = [c for c in claims if c["id"] in gold]
    by_doc: dict[str, list[dict]] = {}
    for c in claims:
        by_doc.setdefault(c["document"], []).append(c)
    out = []
    with session_scope() as s:
        for c in claims:
            g = gold[c["id"]]
            doc = docs.get(g["sha256"])
            rows = s.execute(select(Chunk.text_norm, Chunk.text_en, Chunk.char_start, Chunk.char_end)
                             .where(Chunk.doc_id == doc["doc_id"], Chunk.page_no == g["page"])).all() if doc else []
            hold = [r for r in rows if r.char_start <= g["span_start"] < r.char_end]
            if not hold:
                continue
            others = [o for o in by_doc[c["document"]] if gold[o["id"]]["page"] != g["page"] and o["lang"] == c["lang"]]
            other = random.Random(c["id"]).choice(others)["right"] if others else None
            out.append({**c, "other": other, "passage": hold[0].text_norm, "passage_en": hold[0].text_en})
    random.Random(3).shuffle(out)
    return out[:limit] if limit else out


def _auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    p, n = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((p > n) + 0.5 * (p == n)).mean())


def score_all(cases: list[dict], progress=print) -> None:
    """Adds c["scores"][check][right|wrong|other]."""
    from app.answer.verify import Citation, Sentence, check_numbers
    from app.answer.doubt import together, windows
    from app.ml.nli import get_nli
    from app.ml.reranker import get_reranker
    from app.ml.translate import get_translator

    nli, reranker, t0 = get_nli(), get_reranker(), time.perf_counter()
    for i, c in enumerate(cases, 1):
        kinds = [k for k in ("right", "wrong", "other") if c.get(k)]
        texts = [c[k] for k in kinds]
        sc: dict[str, dict] = {}
        nums = []
        for t in texts:
            s = Sentence(t, [Citation(1, "")])
            check_numbers(s, {1: c["passage"]})
            nums.append(1.0 if s.kept else 0.0)
        sc["numbers"] = dict(zip(kinds, nums))
        sc["nli"] = dict(zip(kinds, nli.entailment([(c["passage"], t) for t in texts])))
        wins = windows(c["passage"])
        flat = nli.entailment([(w, t) for t in texts for w in wins])
        sc["nli windows"] = {k: max(flat[j * len(wins):(j + 1) * len(wins)]) for j, k in enumerate(kinds)}
        en = texts if c["lang"] == "en" else get_translator().to_english(texts, c["lang"])
        source = c["passage_en"] or c["passage"]
        wins = windows(source)
        flat = nli.entailment([(w, t) for t in en for w in wins])
        sc["nli english windows"] = {k: max(flat[j * len(wins):(j + 1) * len(wins)]) for j, k in enumerate(kinds)}
        sc["app: support"] = {k: together(sc["nli windows"][k], sc["nli english windows"][k]) for k in kinds}
        sc["relevance"] = dict(zip(kinds, reranker.score(c["question"], texts)))
        c["scores"] = sc
        if i % 50 == 0:
            progress(f"  {i}/{len(cases)}, {time.perf_counter() - t0:.0f} s")


def summary(cases: list[dict]) -> dict:
    tune, test = [c for c in cases if c["split"] != "test"], [c for c in cases if c["split"] == "test"]
    out = {"tuned_on": len(tune), "tested_on": len(test), "keep_right": KEEP, "checks": {}}
    for check in cases[0]["scores"]:
        rows = {}
        for lang in ("all", "en", "hi", "mr"):
            def vals(group, kind):
                return [c["scores"][check][kind] for c in group
                        if (lang == "all" or c["lang"] == lang) and kind in c["scores"][check]]
            tau = 0.5 if check == "numbers" else float(np.quantile([c["scores"][check]["right"] for c in tune], 1 - KEEP))
            right = vals(test, "right")
            if not right:
                continue
            row = {"n": len(right), "threshold": round(tau, 4), "right_lost": float(np.mean([v < tau for v in right]))}
            for kind in ("wrong", "other"):
                v = vals(test, kind)
                row[f"{kind}_caught"] = float(np.mean([x < tau for x in v])) if v else None
                row[f"auc_{kind}"] = _auc(vals(cases, "right"), vals(cases, kind))
            rows[lang] = row
        out["checks"][check] = rows
    return out


NAMES_OUT = {"numbers": "Figure check (in the app: removes)", "nli": "NLI, whole passage", "nli windows": "NLI, three-sentence windows",
             "nli english windows": "NLI, windows, in English", "app: support": "NLI, both languages averaged (in the app: marks)",
             "relevance": "Close to the question (in the app: marks)"}


def markdown(result: dict) -> str:
    """The table for docs/results."""
    cases = result["cases"]
    test = [c for c in cases if c["split"] == "test"]
    pct = lambda v: "–" if v is None else f"{v:.0%}"  # noqa: E731
    out = ["# Can the checks tell a right answer sentence from a wrong one?", "", f"> {data.AI_NOTE}", "",
           f"- **Command:** `{result['meta']['command']}` · **date:** {result['meta']['date']}",
           f"- **Claims:** `bench/claims.jsonl`; thresholds lose 5% of right sentences on the {result['tuned_on']} train and dev claims; "
           f"the table is the {result['tested_on']} test claims", "",
           "| Check | Right sentences hit | One fact altered: caught | in English | in Hindi | in Marathi | True but off the question: caught |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    for check, rows in result["checks"].items():
        lang = [pct(rows[x]["wrong_caught"]) if x in rows else "–" for x in ("en", "hi", "mr")]
        out.append(f"| {NAMES_OUT.get(check, check)} | {pct(rows['all']['right_lost'])} | {pct(rows['all']['wrong_caught'])} | "
                   + " | ".join(lang) + f" | {pct(rows['all']['other_caught']) if check == 'relevance' else '–'} |")
    tau = result["checks"]["app: support"]["all"]["threshold"]
    hit = lambda c, k: c["scores"]["app: support"][k] < tau or c["scores"]["numbers"][k] < 0.5  # noqa: E731
    row = [pct(float(np.mean([hit(c, "wrong") for c in test if x in ("all", c["lang"])]))) for x in ("all", "en", "hi", "mr")]
    out.append(f"| **Figure check and both-language NLI together** | {pct(float(np.mean([hit(c, 'right') for c in test])))} | "
               + " | ".join(row) + " | – |")
    out += ["", "The last column is for the question check alone: the others compare a sentence with the passage it cites, and an "
            "off-question sentence really is on the page it cites. Its test claims are fewer "
            f"({sum(bool(c.get('other')) for c in test)}), because not every document has a second question in the same language."]
    return "\n".join(out) + "\n"
