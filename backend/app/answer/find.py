"""Finding the evidence for a question, however loosely it is asked (decision log, 2026-12-30).

1. Classify it locally (app/retrieval/intent.py).
2. overview -> a sample across the document. Anything else is searched as typed; a follow-up is
   first written out in full.
3. If the evidence is weak, try again: fix spelling against the document's vocabulary, drop filler
   ("mentioned in this document") and search the wordings the answer model proposes as well.
4. A broad question that still scores low goes to the answer model with the closest passages; a
   specific one is refused by the evidence gate, as before.

`find` yields ("stage", name) while it works and ends with ("result", Found). The app and the
evaluation (python -m eval vague) both use it, so what is measured is what runs.
"""

import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field, replace

from anyio import to_thread

from ..ingest.normalize import script_of
from ..llm.base import AnswerProvider
from ..retrieval import rewrite as rw
from ..retrieval.hybrid import Retrieval, retrieve
from ..retrieval.intent import Intent, classify
from ..retrieval.overview import overview
from ..retrieval.query import analyse_query


@dataclass
class Found:
    retrieval: Retrieval
    intent: Intent
    understood: str | None = None  # the question as Sakshya read it, when that differs from what was typed
    searched: list[str] = field(default_factory=list)  # the extra wordings searched
    rewrite_model: str | None = None  # None: only local steps were used
    first_score: float | None = None  # the best score before the second search, when there was one
    guidance: str | None = None

    def as_dict(self) -> dict:
        return {**self.intent.as_dict(), "understood": self.understood, "searched": self.searched,
                "rewrite_model": self.rewrite_model, "first_score": self.first_score}


# "how many peons" was declined over a Marathi page that gives the number of शिपाई posts.
BROAD_GUIDANCE = ("The question is short or loosely worded, and the passages may say it in other words or another "
                  "language. Work out what it most likely asks about this document. If a passage states that fact, "
                  "rule, amount or list, answer with it. If they state something close to it but not "
                  "the thing named (lunch hours when breakfast was asked), say plainly that the thing named is not "
                  "mentioned. If they are only about a related subject, say that they do not answer the question.")


def _known_word(word: str) -> bool:
    return word in COMMON


# Frequent question words the document may not contain, which must not be "corrected".
COMMON = set("about above after again allowed amount apply available before being below between change chapter compare "
             "could count country cover current define definition describe detail details different document documents "
             "during email every example explain field first found general given government happen important include "
             "information issue issued known language later learn limit listed location maximum meaning mention "
             "mentioned minimum money month number office other people person phone place point points possible price "
             "process purpose question reason receive required result right rules salary section should skills start "
             "status student students subject submit summary summarize their there these things title today topic "
             "total under until using value website where which while whose women world would write written years".split())


async def find(question: str, doc_ids: list[str] | None, earlier: list[str], provider: AnswerProvider,
               route: str | None = None) -> AsyncIterator[tuple[str, object]]:
    intent = classify(question, bool(earlier))
    if route is not None:  # a forced route (evaluation, demos) searches exactly what was typed
        intent = replace(intent, kind="specific", reason="The route was set by the request.")
        r = await to_thread.run_sync(lambda: retrieve(question, doc_ids, route=route))
        yield "result", Found(r, intent)
        return

    analysis = await to_thread.run_sync(analyse_query, question)
    if intent.kind == "overview":
        r = await to_thread.run_sync(overview, question, doc_ids, analysis)
        yield "result", Found(r, intent, guidance=r.guidance)
        return

    timings: dict[str, float] = {}
    search_as, proposal = question, None
    if intent.kind == "followup":
        yield "stage", "understanding"
        t = time.perf_counter()
        proposal = await rw.rewrite(question, doc_ids, earlier, provider)
        timings["rewrite"] = round((time.perf_counter() - t) * 1000, 1)
        search_as = (proposal and (proposal.question or proposal.queries[0])) or rw.local_followup(question, earlier)
        full = await to_thread.run_sync(analyse_query, search_as)
        # Answer in the language and script the user just typed, not the rewrite's.
        analysis = replace(full, lang=analysis.lang, romanized=analysis.romanized, script=analysis.script) \
            if analysis.lang in ("en", "hi", "mr") and len(question.split()) > 2 else full

    broad = intent.kind != "specific"
    r = await to_thread.run_sync(lambda: retrieve(search_as, doc_ids, route=None, analysis=analysis, loose=broad))
    found = Found(r, intent, understood=search_as if search_as != question else None,
                  rewrite_model=proposal.model if proposal else None)

    if not r.gate.passed:
        yield "stage", "rephrasing"
        found.first_score = round(r.gate.score, 4)
        t = time.perf_counter()
        fixed = await to_thread.run_sync(lambda: rw.correct_spelling(search_as, doc_ids, _known_word))
        if proposal is None:
            proposal = await rw.rewrite(fixed or question, doc_ids, earlier, provider)
        timings["rewrite"] = round(timings.get("rewrite", 0) + (time.perf_counter() - t) * 1000, 1)
        # The first two wordings are also reranked, so the model's come first when there are any.
        extra = [*(proposal.queries[:3] if proposal else []), fixed or intent.focus]
        extra = list(dict.fromkeys(x for x in extra if x and x != search_as))[:4]
        if proposal:
            found.rewrite_model = proposal.model
            # Shown to the user as "Read as", so only when it is in the script they typed.
            same = proposal.question and script_of(proposal.question) == script_of(question)
            found.understood = (proposal.question if same else None) or fixed or found.understood
        else:
            found.understood = fixed or found.understood
        analysis = replace(analysis, expansions=extra)
        r = await to_thread.run_sync(lambda: retrieve(search_as, doc_ids, route=None, analysis=analysis, broad=broad,
                                                     loose=True))
        found.retrieval, found.searched = r, extra
    notes = [f"Read the question as: {found.understood}"] if found.understood else []
    # On screen, only in the script the user typed: a Marathi "Read as" under an English question confuses.
    if found.understood and script_of(found.understood) != script_of(question):
        found.understood = None
    if broad:
        notes.append(BROAD_GUIDANCE)
    found.guidance = "\n".join(notes) or None
    r.latency_ms.update(timings)
    yield "result", found
