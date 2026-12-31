"""Which small model should answer on the laptop? (plan section 7.3)

    python -m eval local-models prepare --n 40          # dev questions with the passages Sakshya found
    python -m eval local-models run <a.gguf> [<b.gguf>]  # each model answers the same requests, offline
    python -m eval judge answers eval/results/local-*.json

Every model gets the same questions, passages and prompt, so only the model differs. Its answers go
through the app's own checks (citations, numbers, language). Dev questions only.
"""

import asyncio
import json
import random
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

from app import config

from . import data, metrics, runtime

RESULTS = Path(__file__).resolve().parent / "results"
REQUESTS = RESULTS / "local-requests.json"
PORT = 8082


def prepare(questions_file: str, n: int, seed: int = 11, split: str = "dev", out: str | None = None) -> None:
    from app.answer.service import passage_for, passages_for
    from app.answer.fidelity import language_instruction
    from app.retrieval.hybrid import retrieve

    docs = data.documents()
    pool = data.load_questions(questions_file, split)
    random.Random(seed).shuffle(pool)
    groups: dict[str, list] = {}  # even over the ways of asking; about one in six has no answer
    for q in pool:
        groups.setdefault("none" if not q["answerable"] else q["lang"] + ("-latn" if q["slice"] == "romanized" else ""), []).append(q)
    quota = {g: max(1, round(n * (0.16 if g == "none" else 0.84 / (len(groups) - 1)))) for g in groups}
    chosen = [q for g, qs in groups.items() for q in qs[:quota[g]]]
    if n >= len(pool):
        chosen = pool
    path, out = Path(out) if out else REQUESTS, []
    for q in chosen:
        r = retrieve(q["question"], [docs[q["sha256"]]["doc_id"]], tau=0.0)
        out.append({**{k: q[k] for k in ("id", "question", "lang", "slice", "answerable", "script")},
                    "gold": sorted(list(p) for p in data.gold_pages(q, docs)), "answer_language": language_instruction(r.analysis),
                    "pages": {c.chunk_id: [r.chunks[c.chunk_id].doc_id, r.chunks[c.chunk_id].page_no] for c in r.top},
                    "plain": [passage_for(r.chunks[c.chunk_id]).as_dict() for c in r.top],
                    "passages": [p.as_dict() for p in passages_for([r.chunks[c.chunk_id] for c in r.top])]})
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf8")
    print(f"{len(out)} requests: { {g: min(quota[g], len(v)) for g, v in groups.items()} }")


def _wait(url: str, proc, seconds: int = 240) -> None:
    for _ in range(seconds):
        if proc.poll() is not None:
            raise SystemExit("llama-server stopped while loading (see its log)")
        try:
            if urllib.request.urlopen(url, timeout=2).status == 200:
                return
        except OSError:
            time.sleep(1)
    raise SystemExit("llama-server did not become ready")


def _rss_mb(pid: int) -> int | None:
    """Peak memory of the model's process so far."""
    try:
        if sys.platform == "win32":
            out = subprocess.run(["powershell", "-NoProfile", "-Command", f"(Get-Process -Id {int(pid)}).PeakWorkingSet64"],
                                 capture_output=True, text=True, timeout=20).stdout
            return round(int(out.strip()) / 1e6)
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM"):
                return round(int(line.split()[1]) / 1e3)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


async def _one(provider, item: dict) -> dict:
    from app.answer.fidelity import check_and_repair
    from app.answer.verify import verify
    from app.llm.base import AnswerRequest, Passage, ProviderError
    from app.retrieval.query import QueryAnalysis

    passages = [Passage.from_dict(p) for p in item["passages"]]
    t0, first, result = time.perf_counter(), None, None
    row = {k: item[k] for k in ("id", "question", "lang", "slice", "answerable", "gold")}
    try:
        async for ev in provider.stream(AnswerRequest(item["question"], passages, answer_language=item["answer_language"])):
            if ev.kind == "delta" and first is None:
                first = time.perf_counter() - t0
            elif ev.kind == "result":
                result = ev.result
    except ProviderError as exc:
        return {**row, "answered": False, "error": exc.code, "seconds": round(time.perf_counter() - t0, 1)}
    total = time.perf_counter() - t0
    v = verify(result.segments, {p.chunk_id: p.text for p in passages}, item["question"])
    row.update(answered=not v.abstain, error=None, raw=result.text, answer=" ".join(s.text for s in v.kept),
               sentences=len(v.sentences), removed=[s.reason for s in v.removed], first_token_s=round(first or total, 1),
               seconds=round(total, 1), usage=result.usage, status=result.status)
    cited = {tuple(item["pages"][str(c)]) for s in v.kept for c in s.chunk_ids if str(c) in item["pages"]}
    row["citation_precision"], row["citation_recall"] = metrics.citation_pr(cited, {tuple(g) for g in item["gold"]})
    if row["answered"]:
        script = "latin" if item["script"] == "latin" else "devanagari"
        a = QueryAnalysis(item["question"], item["question"], script, item["lang"])
        a.romanized = item["slice"] == "romanized"
        fid = check_and_repair([s.text for s in v.kept], a)
        row.update(lang_match=fid.lang_match, script_match=fid.script_match, final=" ".join(fid.texts))
    return row


def run(models: list[str], limit: int | None, requests: str | None = None, old: bool = False,
        top: int | None = None) -> None:
    from app.llm.__main__ import server_command
    from app.llm.openai_compat import LOCAL, OpenAICompatProvider
    from dataclasses import replace

    items = json.loads((Path(requests) if requests else REQUESTS).read_text(encoding="utf8"))[:limit]
    tag = (f"-{Path(requests).stem}" if requests else "") + ("-old" if old else "") + (f"-top{top}" if top else "")
    if top:
        items = [{**i, "passages": i["passages"][:top], "plain": i["plain"][:top]} for i in items]
    if old:
        items = [{**i, "passages": i["plain"]} for i in items]
    for name in models:
        path = Path(name)
        log = (RESULTS / f"local-{path.stem}.log").open("w", encoding="utf8")
        proc = subprocess.Popen(server_command(path, PORT), stdout=log, stderr=log)
        try:
            t0 = time.perf_counter()
            _wait(f"http://127.0.0.1:{PORT}/health", proc)
            load_s = time.perf_counter() - t0
            provider = OpenAICompatProvider(replace(LOCAL, base_url=f"http://127.0.0.1:{PORT}/v1", timeout_s=400), path.stem)
            provider.configured = lambda: True
            rows, peak = [], 0
            out = RESULTS / f"local-{path.stem}{tag}-{datetime.now():%Y%m%d-%H%M%S}.json"

            async def go() -> None:
                nonlocal peak
                for i, item in enumerate(items, 1):
                    rows.append(await _one(provider, item))
                    if i % 10 == 0 or i == len(items):
                        peak = max(peak, _rss_mb(proc.pid) or 0)
                    r = rows[-1]
                    print(f"  {path.stem} {i}/{len(items)} {r['lang']} {'answered' if r['answered'] else r.get('error') or 'declined'} "
                          f"{r['seconds']} s", flush=True)
                    save()

            def save() -> None:
                done = [r for r in rows if not r["error"]]
                ans = [r for r in done if r["answered"]]
                summary = {"questions": len(rows), "answered": len(ans), "errors": len(rows) - len(done),
                           "seconds_median": metrics.percentile([r["seconds"] for r in done], 50),
                           "seconds_p95": metrics.percentile([r["seconds"] for r in done], 95),
                           "first_token_median": metrics.percentile([r["first_token_s"] for r in done], 50),
                           "language_ok": metrics.mean(float(bool(r["lang_match"])) for r in ans if r.get("lang_match") is not None),
                           "script_ok": metrics.mean(float(bool(r["script_match"])) for r in ans if r.get("script_match") is not None),
                           "citation_precision": metrics.mean(r["citation_precision"] for r in ans if r["answerable"]),
                           "load_seconds": round(load_s, 1), "peak_rss_mb": peak, "file_gb": round(path.stat().st_size / 1e9, 2)}
                out.write_text(json.dumps({"meta": {"model": path.stem, "command": runtime.command(), "date": runtime.now(),
                                                    "machine": runtime.machine(), "note": data.AI_NOTE},
                                           "summary": summary, "questions": rows}, ensure_ascii=False, indent=1), encoding="utf8")

            asyncio.run(go())
            print(out.read_text(encoding="utf8").split('"questions": [')[0][-700:])
        finally:
            proc.terminate()
            proc.wait(timeout=20)
            log.close()
