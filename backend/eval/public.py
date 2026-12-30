"""Sanity checks on public sets with human-written questions (plan section 8.3).

    python -m eval public --set indicqa-hi --n 300          # also indicqa-mr, miracl-hi
    python -m eval public --set indicqa-mr --romanized      # the same questions typed in Roman letters

IndicQA (AI4Bharat, CC-BY-4.0): find the article that holds the answer. The romanized questions are
AI4Bharat's own release (ai4bharat/IndicQA-romanized), romanized by machine; each system is run on them
as typed and with IndicXlit's Devanagari view added (hypothesis H3). MIRACL-Hindi: the questions'
own 100 candidates each (the MTEB reranking pool), not the full Wikipedia corpus, so its numbers are not
comparable with MIRACL's leaderboard. Files: data/bench/public (see fetch()).
"""

import json
import random
import time
import urllib.request

import numpy as np

from app import config
from app.retrieval.hybrid import WEIGHTS, fuse

from . import metrics
from .bootstrap import bootstrap_mean, paired_bootstrap
from .noise import _MemoryIndex

FOLDER = config.BACKEND_DIR.parent / "data" / "bench" / "public"
HF = "https://huggingface.co/datasets/"
FILES = {
    **{f"iq-{la}-{k}.parquet": f"mteb/IndicQARetrieval/resolve/main/{la}-{k}/test-00000-of-00001.parquet"
       for la in ("hi", "mr") for k in ("corpus", "qrels", "queries")},
    **{f"iq-{la}.json": f"ai4bharat/IndicQA/resolve/main/data/indicqa.{la}.json" for la in ("hi", "mr")},
    **{f"rom-{la}.parquet": f"ai4bharat/IndicQA-romanized/resolve/main/indicqa.{la}/test-00000-of-00001.parquet"
       for la in ("hi", "mr")},
    **{f"mir-{k}.parquet": f"mteb/MIRACLReranking/resolve/main/hi-{k}/dev-00000-of-00001.parquet"
       for k in ("corpus", "qrels", "queries", "top_ranked")},
}
CHUNK_CHARS = 1100  # about the app's 200-350 tokens


def fetch() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        if not (FOLDER / name).exists():
            urllib.request.urlretrieve(HF + url, FOLDER / name)


def _table(name: str) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(FOLDER / name).to_pylist()


def _chunks(text: str) -> list[str]:
    from app.ingest.chunking import sentence_spans

    out, start, end = [], None, 0
    for s, e in sentence_spans(text):
        if start is not None and e - start > CHUNK_CHARS:
            out.append(text[start:end])
            start = s
        start, end = (s if start is None else start), e
    if start is not None:
        out.append(text[start:end])
    return out or [text]


def load(which: str, n: int, romanized: bool, seed: int = 5) -> tuple[list[tuple[str, str]], list[dict]]:
    """((document id, chunk text) list, questions with their relevant document ids)."""
    kind, lang = which.split("-")
    pre = "iq-" + lang if kind == "indicqa" else "mir"
    corpus = {r["_id"]: r["text"] for r in _table(f"{pre}-corpus.parquet")}
    rel: dict[str, set] = {}
    for r in _table(f"{pre}-qrels.parquet"):
        if float(r["score"]) > 0:
            rel.setdefault(r["query-id"], set()).add(r["corpus-id"])
    questions = [{"id": r["_id"], "question": r["text"], "gold": rel[r["_id"]], "lang": lang}
                 for r in _table(f"{pre}-queries.parquet") if rel.get(r["_id"])]
    pools = {}
    if kind == "miracl":
        pools = {r["query-id"]: set(r["corpus-ids"]) for r in _table("mir-top_ranked.parquet")}
    if romanized:  # row i of the romanized file is row i of the original one
        items = json.loads((FOLDER / f"iq-{lang}.json").read_text(encoding="utf8"))
        original = [qa["question"] for a in items["data"] for p in a["paragraphs"] for qa in p["qas"]]
        rows = _table(f"rom-{lang}.parquet")
        if len(original) != len(rows):
            raise SystemExit(f"cannot align: {len(original)} questions, {len(rows)} romanized")
        roman = {o.strip(): r["question"] for o, r in zip(original, rows)}
        questions = [{**q, "native": q["question"], "question": roman[q["question"].strip()]} for q in questions
                     if roman.get(q["question"].strip())]
    random.Random(seed).shuffle(questions)
    questions = questions[:n]
    for q in questions:
        q["pool"] = pools.get(q["id"])
    keep = set().union(*(q["pool"] for q in questions)) if pools else set(corpus)
    return [(d, c) for d in corpus if d in keep for c in _chunks(corpus[d])], questions


def _docs(order: list[int], owner: list[str]) -> list[str]:
    return list(dict.fromkeys(owner[i] for i in order))


def run(which: str, n: int, romanized: bool, rerank_top: int, progress=print) -> dict:
    from app.ml.embedder import get_embedder
    from app.ml.reranker import get_reranker
    from app.retrieval.query import AnalysisOptions, analyse_query

    pairs, questions = load(which, n, romanized)
    owner, texts = [d for d, _ in pairs], [t for _, t in pairs]
    emb, t0 = get_embedder(), time.perf_counter()
    index = _MemoryIndex(texts, emb.embed_passages)
    progress(f"{which}: {len(set(owner))} documents, {len(texts)} chunks embedded in {time.perf_counter() - t0:.0f} s")
    owner_arr = np.array(owner, dtype=object)
    variants = {"": AnalysisOptions(transliterate=False, translate=False)}
    if romanized:
        variants[" + Devanagari view"] = AnalysisOptions(transliterate=True, translate=False)
    per: dict[str, list[dict]] = {}
    times: dict[str, float] = {}
    for qi, q in enumerate(questions, 1):
        mask = np.isin(owner_arr, list(q["pool"])) if q["pool"] else np.ones(len(owner), dtype=bool)
        for tag, opts in variants.items():
            views = list(analyse_query(q["question"], opts).views().values())
            lists = index.search(views, emb.embed_queries(views), mask, 60)
            fused = [c.chunk_id for c in fuse(lists, WEIGHTS)]
            ranked = {"BM25 words": [i for i, _ in lists["word"]], "E5 dense": [i for i, _ in lists["dense"]],
                      "Hybrid": fused}
            if rerank_top:
                t = time.perf_counter()
                head = fused[:rerank_top]
                scores = np.max([get_reranker().score(v, [texts[i] for i in head]) for v in views], axis=0)
                ranked["Hybrid + reranker"] = [head[i] for i in np.argsort(-scores)] + fused[rerank_top:]
                times["rerank"] = times.get("rerank", 0.0) + time.perf_counter() - t
            for name, order in ranked.items():
                docs = _docs(order, owner)
                per.setdefault(name + tag, []).append({
                    "ndcg@10": metrics.ndcg_at(docs, q["gold"], 10), "recall@5": metrics.recall_at(docs, q["gold"], 5),
                    "mrr@10": metrics.mrr_at(docs, q["gold"], 10)})
        if qi % 50 == 0:
            progress(f"  {qi}/{len(questions)}, {time.perf_counter() - t0:.0f} s")
    table = {name: {k: bootstrap_mean([r[k] for r in rows]) for k in ("ndcg@10", "recall@5", "mrr@10")}
             for name, rows in per.items()}
    nd = {name: [r["ndcg@10"] for r in rows] for name, rows in per.items()}
    pairs_of = [("Hybrid + reranker", "Hybrid"), ("Hybrid", "E5 dense"), ("Hybrid", "BM25 words")]
    if romanized:
        pairs_of = [(f"{s} + Devanagari view", s) for s in ("BM25 words", "E5 dense", "Hybrid", "Hybrid + reranker")]
    diffs = {f"{a} vs {b}": paired_bootstrap(nd[a], nd[b]) for a, b in pairs_of if a in nd and b in nd}
    return {"set": which, "romanized": romanized, "questions": len(questions), "documents": len(set(owner)),
            "chunks": len(texts), "table": table, "ndcg_differences": diffs,
            "seconds": round(time.perf_counter() - t0, 1), "rerank_seconds": round(times.get("rerank", 0.0), 1)}
