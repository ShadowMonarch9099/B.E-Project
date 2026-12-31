"""The learned router (N1, plan section 6.5) and the calibrated evidence gate (N4, section 6.7).

Both are small models trained by `python -m eval train` on the Sakshya-Bench train split and stored as
JSON next to this file (learned/router.json, learned/gate.json), so the app needs no ML library to
use them and a reviewer can read them.

Router: one small set of boosted regression trees per route predicts how well that route will rank the
answer page (nDCG@10); the route with the highest prediction wins, and a near-tie goes to the
cheaper route. Gate: logistic regression over the reranker's scores and the agreement of the routes
gives P(the passages hold the answer); below the threshold the app abstains.

SAKSHYA_ROUTER = learned | rules | hybrid (no choosing) and SAKSHYA_GATE = learned | fixed choose between them and the
hand-written rules / fixed threshold; the defaults follow the evaluation (docs/results).
"""

import json
import math
import os
from functools import lru_cache
from pathlib import Path

FOLDER = Path(__file__).with_name("learned")
ROUTER_MODE = os.environ.get("SAKSHYA_ROUTER", "learned")
GATE_MODE = os.environ.get("SAKSHYA_GATE", "fixed")
COST_ORDER = ("direct", "hybrid", "translate")  # cheapest first; translate needs the question translated
QTYPES = ("numeric", "date", "person", "place", "procedure", "list", "reason")

ROUTER_FEATURES = [
    "romanized", "devanagari", "code_mix", "lang_en", "lang_hi", "lang_mr", "lang_confidence", "length_words",
    "has_number_or_id", "cross_lingual", "doc_english_share", "scanned_share", "doc_mean_ocr_conf",
    "top_dense_ocr_conf", "top_dense_scanned_share", "probe_direct", "probe_translate", "probe_hybrid",
    "gap_translate_direct", "gap_hybrid_direct", *(f"q_{t}" for t in QTYPES)]
# No question length: on the benchmark, longer questions happened to be the unanswerable ones, and a gate
# trained with it let short off-topic questions through ("What is the capital of France?").
GATE_FEATURES = ["best", "second", "third", "mean_top", "margin", "probe_direct", "probe_translate", "probe_hybrid",
                 "agree", "romanized", "cross_lingual", "top_dense_ocr_conf"]


def _number(x, default: float = 0.0) -> float:
    return default if x is None else float(x)


def router_vector(f: dict, probes: dict) -> list[float]:
    p = {r: _number((probes.get(r) or {}).get("best")) for r in COST_ORDER}
    lang, main = f.get("lang"), f.get("doc_main_lang")
    values = {
        "romanized": _number(f.get("romanized")), "devanagari": float(f.get("script") == "devanagari"),
        "code_mix": _number(f.get("code_mix")), "lang_en": float(lang == "en"), "lang_hi": float(lang == "hi"),
        "lang_mr": float(lang == "mr"), "lang_confidence": _number(f.get("lang_confidence")),
        "length_words": min(30.0, _number(f.get("length_words"))),
        "has_number_or_id": _number(f.get("has_number_or_id")),
        "cross_lingual": float(bool(lang and main and lang != main)),
        "doc_english_share": _number(f.get("doc_english_share")), "scanned_share": _number(f.get("scanned_share")),
        "doc_mean_ocr_conf": _number(f.get("doc_mean_ocr_conf"), 1.0),
        "top_dense_ocr_conf": _number(f.get("top_dense_ocr_conf"), 1.0),
        "top_dense_scanned_share": _number(f.get("top_dense_scanned_share")),
        "probe_direct": p["direct"], "probe_translate": p["translate"], "probe_hybrid": p["hybrid"],
        "gap_translate_direct": p["translate"] - p["direct"], "gap_hybrid_direct": p["hybrid"] - p["direct"],
        **{f"q_{t}": float(f.get("question_type") == t) for t in QTYPES}}
    return [values[name] for name in ROUTER_FEATURES]


def gate_vector(top_scores: list[float], f: dict, probes: dict) -> list[float]:
    s = (sorted((_number(x) for x in top_scores), reverse=True) + [0.0] * 3)
    n = max(1, len(top_scores))
    p = {r: _number((probes.get(r) or {}).get("best")) for r in COST_ORDER}
    first = {r: ((probes.get(r) or {}).get("top") or [{}])[0].get("chunk_id") for r in COST_ORDER}
    ids = [x for x in first.values() if x is not None]
    agree = max((ids.count(x) for x in ids), default=0) / 3
    logit = lambda x: math.log((min(max(x, 1e-4), 1 - 1e-4)) / (1 - min(max(x, 1e-4), 1 - 1e-4)))
    lang, main = f.get("lang"), f.get("doc_main_lang")
    values = {"best": logit(s[0]), "second": logit(s[1]), "third": logit(s[2]), "mean_top": sum(s[:n]) / n,
              "margin": s[0] - s[1], "probe_direct": p["direct"], "probe_translate": p["translate"],
              "probe_hybrid": p["hybrid"], "agree": agree, "romanized": _number(f.get("romanized")),
              "cross_lingual": float(bool(lang and main and lang != main)),
              "top_dense_ocr_conf": _number(f.get("top_dense_ocr_conf"), 1.0)}
    return [values[name] for name in GATE_FEATURES]


@lru_cache(maxsize=2)
def load(name: str) -> dict | None:
    path = FOLDER / f"{name}.json"
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else None


def _tree(node: list, x: list[float]) -> float:
    """A tree is [feature, threshold, left, right], or a number at a leaf."""
    while isinstance(node, list):
        node = node[2] if x[node[0]] <= node[1] else node[3]
    return node


def predict_routes(model: dict, x: list[float]) -> dict[str, float]:
    return {r: m["base"] + sum(_tree(t, x) for t in m["trees"]) for r, m in model["routes"].items()}


def pick_route(model: dict, x: list[float]) -> tuple[str, dict[str, float]]:
    scores = predict_routes(model, x)
    best = max(scores.values())
    route = next(r for r in COST_ORDER if scores[r] >= best - model.get("tie", 0.01))
    return route, scores


def gate_probability(model: dict, x: list[float]) -> float:
    z = model["intercept"] + sum(w * (v - m) / s for w, v, m, s in
                                 zip(model["weights"], x, model["mean"], model["scale"]))
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, z))))
