"""Render the two fitted-state blocks for the prompt.

Two programs, two CORRECT attribution methods -- not one method applied twice.

  POTENCY blends two HistGradientBoostingRegressors with a Ridge sequence term.
  Trees have no coefficients, so attribution is TreeSHAP (path-dependent, exact
  additivity, signed). Weights are read from solver.py and asserted, so a change
  to the blend cannot silently leave stale numbers in the prompt.

  TOX is Ridge + additive curves and ships explain(), which returns
  (x - mean) * coef per feature plus the curve terms. That is EXACT and is the
  program's own semantics; approximating it with SHAP would be strictly worse.

Attribution is computed over candidates sampled under the RUN'S OWN grammar, not
over the training pool -- the block must describe behaviour on the distribution
the agent will explore, which is invented exonic gapmers.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
#: For the target label the models are given. Taken from the scorer rather than
#: restated here, so the digest can never describe a different target than the one
#: being scored.
import objective as TS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
W_GBM, W_RANK, W_SEQ = 0.25, 0.50, 0.25


def _check_blend():
    src = open(os.path.join(ROOT, "kit", "potency", "solver.py")).read()
    need = ("prediction = .5*p + .5*q",
            "prediction = .5*prediction + .5*state['rank_model'].predict(x)")
    missing = [n for n in need if n not in src]
    assert not missing, (
        f"potency blend changed; these lines are gone: {missing}. "
        f"W_GBM/W_RANK/W_SEQ = {W_GBM}/{W_RANK}/{W_SEQ} would be stale.")


def potency_block(scorer, cands, top=20):
    _check_blend()
    import shap
    sys.path.insert(0, os.path.join(ROOT, "kit", "potency"))
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_dig_feats", os.path.join(ROOT, "kit", "potency", "aso_features.py"))
    F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
    st = scorer.pstate
    recs = [{"aso": c.aso(scorer.seq), "sugars": c.sugars, "backbone": list(c.bb),
             "target": {"gene": TS.GENE, "frame": TS.FRAME}, "conditions": {}} for c in cands]
    x, names = F.matrix(recs, st["names"])
    tot = np.zeros(len(names))
    for key, w in (("model", W_GBM), ("rank_model", W_RANK)):
        m = st.get(key)
        if m is None:
            continue
        sv = shap.TreeExplainer(m).shap_values(x, check_additivity=True)
        tot += w * np.abs(sv).mean(0)
    sgn = np.zeros(len(names))
    for key, w in (("model", W_GBM), ("rank_model", W_RANK)):
        m = st.get(key)
        if m is not None:
            sgn += w * shap.TreeExplainer(m).shap_values(x, check_additivity=True).mean(0)
    order = np.argsort(-tot)[:top]
    lines = [f"Blend: {W_GBM:.2f}*GBM + {W_RANK:.2f}*rank-GBM + {W_SEQ:.2f}*sequence-Ridge.",
             f"Signed TreeSHAP over {len(cands)} candidates drawn under this run's grammar.",
             f"{'feature':<42}{'effect':>10}{'size':>9}"]
    for j in order:
        lines.append(f"{names[j][:41]:<42}{sgn[j]:+10.4f}{tot[j]:9.4f}")
    return "\n".join(lines)


def tox_block(scorer, cands, top=20):
    """Exact per-feature contributions from the program's own explain()."""
    st = scorer.tstate
    acc, cnt = {}, 0
    for c in cands:
        try:
            e = scorer.tox.explain(c.aso(scorer.seq), c.sugars, list(c.bb), [0] * c.length, st)
        except Exception:
            continue
        if not isinstance(e, dict) or "unfitted_sequence_prior" in e:
            continue
        cnt += 1
        for k, v in e.items():
            if isinstance(v, (int, float)) and k != "baseline":
                a = acc.setdefault(k, [0.0, 0.0])
                a[0] += float(v); a[1] += abs(float(v))
    if not cnt:
        return "(tox explain() returned no per-feature terms)"
    rows = sorted(acc.items(), key=lambda kv: -kv[1][1] / cnt)[:top]
    lines = [f"Ridge + additive curves. EXACT contributions from the program's explain(),",
             f"averaged over {cnt} candidates drawn under this run's grammar. LOWER tox is better.",
             f"{'feature':<42}{'effect':>10}{'size':>9}"]
    for k, (s, a) in rows:
        lines.append(f"{str(k)[:41]:<42}{s / cnt:+10.4f}{a / cnt:9.4f}")
    return "\n".join(lines)
