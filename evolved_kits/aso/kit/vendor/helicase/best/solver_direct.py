"""Direct-regression variant of the efficacy champion — predicts ABSOLUTE % knockdown (MSE), adding
assay CONDITIONS (dosage / transfection / cell line) as features (OligoAI-style). Reuses the
champion's evolved feature menu (_resource_raw + _assemble) + appends condition columns. Glass-box
(exact TreeSHAP: explain() sums to score()).

Split into fit(train) -> artifact (picklable) and load_scorer(artifact) -> score, so the fitted
held-out model can be persisted and reloaded by the experiment. build_scorer(train) is the
one-shot fit+wrap used by the evolution engine.
"""
import os
import sys
from collections import Counter

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import importlib.util as _ilu           # load the champion under a UNIQUE name (avoid `solver` collision)
_cs = _ilu.spec_from_file_location("champ_solver", os.path.join(_HERE, "solver.py"))
CH = _ilu.module_from_spec(_cs); _cs.loader.exec_module(CH)


def _cond_features(ctxs, tcats=None, ccats=None):
    logdose, tr, cl = [], [], []
    for c in ctxs:
        cond = c.get("conditions") or {}
        d = cond.get("dosage_nM")
        logdose.append(np.log1p(float(d)) if isinstance(d, (int, float)) and d == d else np.nan)
        tr.append(str(cond.get("transfection") or ""))
        cl.append(str(cond.get("cell_line") or ""))
    if tcats is None:
        tcats = [k for k, _ in Counter([t for t in tr if t]).most_common(8)]
    if ccats is None:
        ccats = [k for k, _ in Counter([c for c in cl if c]).most_common(8)]
    cols = [np.array(logdose, np.float32)]
    names = ["cond_log_dosage"]
    for v in tcats:
        cols.append(np.array([1.0 if t == v else 0.0 for t in tr], np.float32)); names.append("cond_transf_" + CH._clean(v))
    for v in ccats:
        cols.append(np.array([1.0 if x == v else 0.0 for x in cl], np.float32)); names.append("cond_cell_" + CH._clean(v))
    return np.vstack(cols).T, names, tcats, ccats


def fit(train):
    """-> artifact dict (picklable): {model, names, ei_cats, uc_cats, tcats, ccats, base_const, rules}."""
    import aso_resources as R
    import lightgbm as lgb
    recs = [r for r in (train or []) if isinstance(r, dict) and isinstance(r.get("ctx"), dict)]
    ctxs = [r["ctx"] for r in recs]
    y = np.array([CH._sf(r.get("y"), np.nan) for r in recs], np.float64)
    raws = [CH._resource_raw(R, c) for c in ctxs]
    ei_cats = [k for k, _ in Counter(r["ei"] for r in raws if r["ei"] is not None).most_common(8)]
    uc_cats = [k for k, _ in Counter(r["uc"] for r in raws if r["uc"] is not None).most_common(8)]
    Xb, nb = CH._assemble(ctxs, raws, ei_cats, uc_cats, True)
    Xc, nc, tcats, ccats = _cond_features(ctxs)
    X = np.hstack([Xb, Xc]).astype(np.float32)
    names = list(nb) + list(nc)
    ok = np.isfinite(y)
    mdl = lgb.LGBMRegressor(objective="regression", n_estimators=900, learning_rate=0.04,
                            num_leaves=63, min_child_samples=100, subsample=0.9, subsample_freq=1,
                            colsample_bytree=0.7, reg_lambda=1.0, n_jobs=-1, verbose=-1)
    mdl.fit(X[ok], y[ok])
    base_const = float(mdl.booster_.predict(X[ok][:1], pred_contrib=True)[0, -1])
    C = mdl.booster_.predict(X[ok][np.random.default_rng(0).choice(int(ok.sum()), min(4000, int(ok.sum())), replace=False)],
                             pred_contrib=True)[:, :-1]
    mabs = np.abs(C).mean(0)
    order = np.argsort(-mabs)
    L = ["ASO knockdown (DIRECT) — target=ABSOLUTE %% knockdown; %d features incl assay conditions." % len(names),
         "TOP FEATURES (mean|eff|):"] + ["  %-30s %.4f" % (names[j], mabs[j]) for j in order[:60] if mabs[j] > 0]
    return {"model": mdl, "names": names, "ei_cats": ei_cats, "uc_cats": uc_cats,
            "tcats": tcats, "ccats": ccats, "base_const": base_const, "rules": "\n".join(L)}


def load_scorer(art):
    """artifact -> score(ctx) with .explain / .rules (glass-box)."""
    import aso_resources as R
    booster = art["model"].booster_
    names, F = art["names"], len(art["names"])
    ei_cats, uc_cats, tcats, ccats = art["ei_cats"], art["uc_cats"], art["tcats"], art["ccats"]

    def _row(ctx):
        raw = CH._resource_raw(R, ctx)
        X1, _ = CH._assemble([ctx], [raw], ei_cats, uc_cats, False)
        Xc1, _, _, _ = _cond_features([ctx], tcats, ccats)
        return np.hstack([X1[0], Xc1[0]]).astype(np.float32)

    def explain(ctx):
        try:
            pc = booster.predict(_row(ctx).reshape(1, -1), pred_contrib=True)[0]
            out = {names[j]: float(pc[j]) for j in range(F)}
            out["intercept"] = float(pc[-1])
            return out
        except Exception:
            return {"intercept": float(art["base_const"])}

    def score(ctx):
        try:
            return float(sum(explain(ctx).values()))
        except Exception:
            return float(art["base_const"])

    score.explain = explain
    score.rules = lambda: art["rules"]
    return score


def build_scorer(train):
    return load_scorer(fit(train))
