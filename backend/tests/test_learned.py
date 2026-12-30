"""The trained router and calibrated gate, read from JSON (plan sections 6.5 and 6.7)."""

from app.retrieval import learned
from app.retrieval.router import choose_learned

F = {"lang": "en", "doc_main_lang": "mr", "script": "latin", "romanized": False, "length_words": 4, "question_type": "date"}
P = {"direct": {"best": 0.2, "top": [{"chunk_id": 1}]}, "translate": {"best": 0.9, "top": [{"chunk_id": 2}]},
     "hybrid": {"best": 0.2, "top": [{"chunk_id": 1}]}}


def _model(**leaf):
    at = learned.ROUTER_FEATURES.index("gap_translate_direct")
    return {"tie": 0.01, "routes": {r: {"base": 0.5, "trees": [[at, 0.3, 0.0, leaf.get(r, 0.0)]]} for r in learned.COST_ORDER}}


def test_router_follows_the_trees_and_prefers_the_cheaper_route_on_a_tie():
    assert choose_learned(_model(translate=0.3), F, P).route == "translate"
    tie = choose_learned(_model(), F, P)
    assert tie.route == "direct" and tie.rule == "learned"


def test_vectors_match_their_feature_lists_even_with_missing_values():
    assert len(learned.router_vector({}, {})) == len(learned.ROUTER_FEATURES)
    assert len(learned.gate_vector([], {}, {})) == len(learned.GATE_FEATURES)
    x = dict(zip(learned.GATE_FEATURES, learned.gate_vector([0.9, 0.1], F, P)))
    assert x["best"] > x["second"] and abs(x["agree"] - 2 / 3) < 1e-9 and x["cross_lingual"] == 1.0


def test_gate_probability_rises_with_the_best_score():
    n = len(learned.GATE_FEATURES)
    m = {"weights": [1.0] + [0.0] * (n - 1), "intercept": 0.0, "mean": [0.0] * n, "scale": [1.0] * n}
    low, high = (learned.gate_probability(m, learned.gate_vector([s], F, P)) for s in (0.05, 0.95))
    assert low < 0.1 < 0.9 < high
