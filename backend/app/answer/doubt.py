"""Marks for the reader: "check this sentence" and "this may not answer the question" (plan section 6.7 step 3).

The citation and figure checks (verify.py) catch a sentence without a source and a wrong number. Two mistakes
pass them: a fact altered in words ("may" for "must"), and a true, cited sentence about something else.

- Support: the entailment model scores the sentence against every three-sentence window of the passages it
  cites, once in the original language and once in English (the passage's stored translation, the sentence
  translated); the two best scores are averaged as log-odds. English helps because the model has never seen
  Marathi: it caught 10% of altered Marathi sentences against the whole passage, 43% this way.
- On the question: the reranker scores each sentence against the question. If none scores, the answer is marked.

Both thresholds lose 5% of right sentences on the train and dev part of bench/claims.jsonl. On its test part the
checks (with the figure check) caught 60% of altered sentences and hit 6% of right ones, and caught 74% of
off-question sentences and hit 3% (`python -m eval claims run`). Most answer sentences are right, so removing at
these rates would delete about as many good sentences as bad ones: the app marks them and shows them.

SAKSHYA_DOUBT=off skips this: it saves about 1.1 GB of memory and a few seconds per answer.
"""

import logging
import math
import os
from dataclasses import dataclass, field

from ..ingest.chunking import sentence_spans
from ..ml import nli as nli_mod

log = logging.getLogger("sakshya.doubt")

SUPPORT = float(os.environ.get("SAKSHYA_SUPPORT_THRESHOLD", "0.188"))
ON_QUESTION = float(os.environ.get("SAKSHYA_ON_QUESTION_THRESHOLD", "0.0269"))


@dataclass
class Doubt:
    support: list[float | None] = field(default_factory=list)  # one per sentence; None: could not be checked
    on_question: float | None = None  # the best sentence's score against the question

    def weak(self, i: int) -> bool:
        return i < len(self.support) and self.support[i] is not None and self.support[i] < SUPPORT

    @property
    def off_question(self) -> bool:
        return self.on_question is not None and self.on_question < ON_QUESTION

    def as_log(self) -> dict:
        return {"support": self.support, "on_question": self.on_question, "off_question": self.off_question,
                "weak": [i for i in range(len(self.support)) if self.weak(i)]}


def windows(text: str, size: int = 3) -> list[str]:
    """Every run of three sentences: an entailment model trained on short texts misses a fact inside a long page."""
    parts = [p for p in (text[s:e].strip() for s, e in sentence_spans(text)) if p] or [text]
    return [" ".join(parts[i:i + size]) for i in range(0, max(1, len(parts) - size + 1))]


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def together(native: float, english: float) -> float:
    return 1 / (1 + math.exp(-(_logit(native) + _logit(english)) / 2))


def support(sentences: list[str], english: list[str], passages: list[list[tuple[str, str | None]]]) -> list[float | None]:
    """passages[i]: the (text, English text) of what sentence i cites."""
    pairs, owners = [], []
    for i, (text, en, cited) in enumerate(zip(sentences, english, passages)):
        for native, native_en in cited:
            pairs += [(w, text) for w in windows(native)]
            owners += [(i, 0)] * (len(pairs) - len(owners))
            pairs += [(w, en or text) for w in windows(native_en or native)]
            owners += [(i, 1)] * (len(pairs) - len(owners))
    best: dict[tuple[int, int], float] = {}
    for key, value in zip(owners, nli_mod.get_nli().entailment(pairs) if pairs else []):
        best[key] = max(value, best.get(key, 0.0))
    return [round(together(best[i, 0], best[i, 1]), 4) if (i, 0) in best else None for i in range(len(sentences))]


def check(question_views: list[str], sentences: list[str], lang: str | None, passages: list[list[tuple[str, str | None]]],
          judge_question: bool = True) -> Doubt:
    """`sentences` in their own script (the Devanagari view of a romanized answer). Never raises: an answer
    that could not be checked is shown without a mark."""
    if not nli_mod.DOUBT_ON or not sentences:
        return Doubt()
    try:
        from ..ml.reranker import get_reranker
        from ..ml.translate import get_translator

        english = sentences if lang not in ("hi", "mr") else get_translator().to_english(sentences, lang)
        d = Doubt(support(sentences, english, passages))
        if judge_question:
            d.on_question = round(max(s for q in question_views for s in get_reranker().score(q, sentences)), 4)
        return d
    except Exception:
        log.exception("The support check failed")
        return Doubt()
