"""Passages for a question about a whole document ("what is this document about?").

Search cannot answer these: no passage resembles the question. Instead the answer model gets a
sample that covers the document: its opening passages, then, from each equal stretch of the rest,
the passage closest in meaning to the document as a whole (cosine to the mean E5 vector). For
several documents, the opening of each. The answer still cites pages, and is still verified.
"""

import os
import time

import numpy as np
from sqlalchemy import select

from ..db import Chunk, Document, Embedding, session_scope
from ..ml.embedder import get_embedder
from .chunks import load_chunks
from .hybrid import GATE_TAU, Candidate, GateDecision, Retrieval
from .query import QueryAnalysis
from .router import Decision, features

OVERVIEW_N = int(os.environ.get("SAKSHYA_OVERVIEW_N", "8"))
OPENING = 2
MIN_TOKENS = 25  # shorter chunks are mostly headings, stamps and page numbers

GUIDANCE = ("This question is about the document as a whole. The passages above are a sample from its start to its "
            "end. Say what kind of document it is, who issued it and for whom, and its main points, in three to five "
            "sentences. Do not describe the passages themselves.")
GUIDANCE_MANY = ("This question is about several documents. The passages above are the opening of each. Say in one "
                 "sentence per document what it is about, naming its subject.")


def pick(chunks: list[tuple[int, int]], vectors: dict[int, np.ndarray], n: int = OVERVIEW_N) -> list[int]:
    """Chunk ids in reading order, from [(chunk id, token count)] in reading order."""
    ids = [cid for cid, _ in chunks]
    if len(ids) <= n:
        return ids
    chosen = ids[:OPENING]
    rest = [c for c in chunks[OPENING:]]
    have = [vectors[cid] for cid, _ in chunks if cid in vectors]
    centre = np.mean(have, axis=0) if have else None
    for part in np.array_split(np.arange(len(rest)), n - OPENING):
        group = [rest[i] for i in part]
        full = [cid for cid, tokens in group if tokens >= MIN_TOKENS] or [cid for cid, _ in group]
        if centre is None:
            chosen.append(full[0])
        else:
            chosen.append(max(full, key=lambda cid: float(vectors[cid] @ centre) if cid in vectors else -1.0))
    return chosen


def _sample(doc_ids: list[str] | None, n: int) -> tuple[list[int], int]:
    """(chunk ids, number of documents they come from)."""
    model = get_embedder().name
    with session_scope() as s:
        stmt = select(Document.id).where(Document.status == "indexed").order_by(Document.created_at.desc())
        if doc_ids is not None:
            stmt = stmt.where(Document.id.in_(doc_ids))
        docs = s.scalars(stmt).all()
        if len(docs) != 1:
            out = []
            for d in docs[:max(n, 10)]:
                cid = s.scalar(select(Chunk.id).where(Chunk.doc_id == d).order_by(Chunk.seq).limit(1))
                out += [cid] if cid is not None else []
            return out, len(docs)
        chunks = [(r.id, r.token_count or 0) for r in s.execute(
            select(Chunk.id, Chunk.token_count).where(Chunk.doc_id == docs[0]).order_by(Chunk.seq))]
        vectors = {r.chunk_id: r.emb for r in s.execute(select(Embedding.chunk_id, Embedding.emb).where(
            Embedding.doc_id == docs[0], Embedding.model == model, Embedding.view == "passage"))}
    return pick(chunks, vectors, n), 1


def overview(question: str, doc_ids: list[str] | None, analysis: QueryAnalysis, n: int = OVERVIEW_N) -> Retrieval:
    t0 = time.perf_counter()
    ids, n_docs = _sample(doc_ids, n)
    chunks = load_chunks(ids)
    cands = [Candidate(cid) for cid in ids if cid in chunks]
    if cands:
        reason = ("the question is about the whole document, so passages from its start to its end are read"
                  if n_docs == 1 else f"the question is about {n_docs} documents, so the opening of "
                                      f"{'each' if n_docs == len(cands) else f'the latest {len(cands)}'} is read")
        gate = GateDecision(True, 0.0, GATE_TAU, reason)
    else:
        gate = GateDecision(False, 0.0, GATE_TAU, "nothing is indexed yet")
    decision = Decision("overview", "overview", "The question is about the document as a whole. No single passage "
                        "resembles it, so Sakshya reads a sample across the document instead of searching.",
                        features(analysis, doc_ids, []), {})
    timings = {**analysis.latency_ms, "retrieval_total": round((time.perf_counter() - t0) * 1000, 1)}
    r = Retrieval(question, analysis.normalized, "overview", {}, cands, cands, gate, chunks, timings, analysis)
    r.decision = decision
    r.guidance = GUIDANCE if n_docs == 1 else GUIDANCE_MANY
    return r
