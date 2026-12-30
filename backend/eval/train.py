"""Train the router (N1) and the evidence gate (N4) from retrieval results (plan sections 6.5, 6.7).

    python -m eval run --split train --systems rq1 --scope collection --name collection
    python -m eval run --split train --systems sakshya --scope wrong-document --name offtopic
    python -m eval train eval/results/train-*-pooled.json eval/results/train-offtopic*.json --dev <the same for dev>

Reads the per-question rows that `eval run` wrote: the features, probes and each fixed route's
nDCG@10. The router is checked by cross-validation grouped by document, against the best fixed route,
the hand-written rules and the oracle. The gate's threshold is chosen on dev. Test rows are refused.
"""

import json
from datetime import date
from pathlib import Path

import numpy as np

from app.retrieval import learned

from . import metrics

ROUTES = learned.COST_ORDER


def rows(paths: list[str], splits: set[str]) -> list[dict]:
    out = []
    for p in paths:
        run = json.loads(Path(p).read_text(encoding="utf8"))
        for q in run["questions"]:
            q["scope"] = run["scope"]
            if q.get("skipped"):
                continue
            if q.get("split") not in splits:
                raise SystemExit(f"{p} holds a {q.get('split')} question; training uses only {sorted(splits)}.")
            out.append(q)
    return out


def _tree(t, node: int = 0):
    if t.children_left[node] == -1:
        return round(float(t.value[node][0][0]), 5)
    return [int(t.feature[node]), round(float(t.threshold[node]), 6), _tree(t, t.children_left[node]),
            _tree(t, t.children_right[node])]


def fit_router(X, Y, trees: int, depth: int, leaf: int) -> dict:
    from sklearn.ensemble import GradientBoostingRegressor

    routes = {}
    for i, r in enumerate(ROUTES):
        m = GradientBoostingRegressor(n_estimators=trees, max_depth=depth, min_samples_leaf=leaf, learning_rate=0.05,
                                      subsample=0.8, random_state=7).fit(X, Y[:, i])
        routes[r] = {"base": round(float(m.init_.constant_[0][0]), 5),
                     "trees": [_scaled(_tree(e[0].tree_), 0.05) for e in m.estimators_]}
    return {"routes": routes, "tie": 0.01}


def _scaled(t, rate: float):
    return [t[0], t[1], _scaled(t[2], rate), _scaled(t[3], rate)] if isinstance(t, list) else round(t * rate, 6)


def train_router(data: list[dict]) -> tuple[dict, dict]:
    from sklearn.model_selection import GroupKFold

    # In one document the routes find nearly the same pages; the choice matters in the collection.
    data = [q for q in data if q["answerable"] and q["scope"] == "collection"]
    X = np.array([learned.router_vector(q["systems"]["sakshya"]["features"], q["systems"]["sakshya"]["probes"]) for q in data])
    Y = np.array([[q["systems"][f"route:{r}"]["ndcg@10"] for r in ROUTES] for q in data])
    groups = [q["document"] for q in data]
    folds = list(GroupKFold(n_splits=5).split(X, Y, groups))
    best = None
    for trees, depth, leaf in [(20, 1, 10), (40, 1, 10), (40, 2, 10), (80, 2, 15)]:
        got = np.zeros(len(data))
        for tr, te in folds:
            model = fit_router(X[tr], Y[tr], trees, depth, leaf)
            for i in te:
                got[i] = Y[i, ROUTES.index(learned.pick_route(model, list(X[i]))[0])]
        if best is None or got.mean() > best[0]:
            best = (got.mean(), (trees, depth, leaf), got)
    rules = np.array([q["systems"]["sakshya"]["ndcg@10"] for q in data])
    fixed = {r: round(float(Y[:, i].mean()), 4) for i, r in enumerate(ROUTES)}
    model = fit_router(X, Y, *best[1])
    report = {"questions": len(data), "documents": len(set(groups)), "cv_ndcg": round(float(best[0]), 4),
              "settings": dict(zip(("trees", "depth", "min_leaf"), best[1])), "rules_ndcg": round(float(rules.mean()), 4),
              "fixed_ndcg": fixed, "oracle_ndcg": round(float(Y.max(1).mean()), 4),
              "questions_where_routes_differ": int((Y.max(1) - Y.min(1) > 0.01).sum())}
    return {**model, "features": learned.ROUTER_FEATURES, "trained": {**report, "on": str(date.today())}}, report


def _gate_xy(data: list[dict]):
    X, y = [], []
    for q in data:
        r = q["systems"]["sakshya"]
        X.append(learned.gate_vector(r["top_scores"], r["features"], r["probes"]))
        y.append(int(bool(q["answerable"] and r.get("evidence_in_top"))))
    return np.array(X), np.array(y)


def train_gate(train: list[dict], dev: list[dict], max_risk: float) -> tuple[dict, dict]:
    from sklearn.linear_model import LogisticRegression

    # Whole collection, chosen document, and the wrong document (off-topic questions): the benchmark's own
    # unanswerable questions are all near misses, and a gate trained on those alone let off-topic ones through.
    X, y = _gate_xy(train)
    mean, scale = X.mean(0), np.where(X.std(0) > 1e-9, X.std(0), 1.0)
    # Weak, balanced regularisation: 12 features, a few hundred questions.
    m = LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000).fit((X - mean) / scale, y)
    model = {"features": learned.GATE_FEATURES, "weights": [round(float(w), 5) for w in m.coef_[0]],
             "intercept": round(float(m.intercept_[0]), 5), "mean": [round(float(v), 6) for v in mean],
             "scale": [round(float(v), 6) for v in scale]}
    Xd, yd = _gate_xy(dev)
    conf = [learned.gate_probability(model, list(x)) for x in Xd]
    raw = [q["systems"]["sakshya"]["gate_score"] for q in dev]
    error = [not v for v in yd]
    points = []
    for tau in sorted({round(c, 3) for c in conf}):
        kept = [e for c, e in zip(conf, error) if c >= tau]
        if not kept:  # the highest value, rounded up
            continue
        right = sum(1 for c, e in zip(conf, error) if (c >= tau) != e)
        points.append((right / len(conf), sum(kept) / len(kept), len(kept) / len(conf), tau))
    ok = [p for p in points if p[1] <= max_risk]
    chosen = max(ok, key=lambda p: p[2]) if ok else max(points)
    model["tau"] = chosen[3]
    report = {"train_questions": len(train), "dev_questions": len(dev), "tau": chosen[3], "dev_risk": round(chosen[1], 3),
              "dev_coverage": round(chosen[2], 3), "dev_correct_decisions": round(chosen[0], 3), "max_risk": max_risk,
              "met_max_risk": bool(ok), "dev_aurc_calibrated": metrics.risk_coverage(conf, error)["aurc"],
              "dev_aurc_best_score": metrics.risk_coverage(raw, error)["aurc"]}
    for scope in sorted({q["scope"] for q in dev}):
        sub = [(c, q) for c, q in zip(conf, dev) if q["scope"] == scope]
        yes, no = [c for c, q in sub if q["answerable"]], [c for c, q in sub if not q["answerable"]]
        report[f"dev_{scope}"] = {"answerable_kept": f"{sum(c >= chosen[3] for c in yes)}/{len(yes)}",
                                  "unanswerable_refused": f"{sum(c < chosen[3] for c in no)}/{len(no)}"}
    model["trained"] = {**report, "on": str(date.today())}
    return model, report


def main(args) -> None:
    train = rows(args.results, {"train"})
    dev = rows(args.dev, {"dev"})
    learned.FOLDER.mkdir(exist_ok=True)
    out = {}
    for name, (model, report) in {"router": train_router(train), "gate": train_gate(train, dev, args.max_risk)}.items():
        (learned.FOLDER / f"{name}.json").write_text(json.dumps(model) + "\n", encoding="utf8")
        out[name] = report
    print(json.dumps(out, indent=2))
