"""Describe what fit() learned, for whoever reads this kit.

This is the tox program's own renderer. `render(state) -> str` is the whole contract:
`state` is exactly what `fit()` returned, and the harness writes the result to
FITTED_STATE.md, overwriting it on every refit.

Why it lives here and not in the harness: the harness cannot label a fitted array without
knowing what this program meant by it. What it rendered before was the program's
`explain()` output averaged over 200 drawn designs -- twenty coarse view names with mean
contributions. That is a different object from the fit. An averaged contribution says how
much a view moved the prediction on typical designs; a coefficient says what happens if
you change the feature. The 465 fitted features collapsed into those twenty rows, and the
largest single weight in the model -- chem:PS_fraction, +1.44 -- did not appear at all.

So this file prints the fit: every feature by name, with its signed coefficient.

Sign convention: LOWER tox is better, so a POSITIVE coefficient means that feature makes
the molecule worse.

The coefficients act on centred features, `coef . (x - mean)`, blended with the additive
curves by `curve_weight`. They are in the features' own units, which differ between
families, so a coefficient is comparable within a family and only roughly across them.
"""

import numpy as np

TOP = 12            # named coefficients listed per family
FAMILY_TOP = 40     # families are listed in full up to this size

# What each feature that reads the per-linkage PS vector is counting. These are the only
# features in the model through which the PLACEMENT of a linkage, rather than the number
# of them, reaches the prediction -- so they are spelled out rather than left as names.
PS_LEGEND = {
    "chem:PS_total":       "PS linkages, counted",
    "chem:PS_fraction":    "PS linkages / (n-1)",
    "chem:PS_gap":         "PS at linkages with DNA on both sides",
    "chem:PS_wing5":       "PS inside the 5' wing",
    "chem:PS_wing3":       "PS inside the 3' wing",
    "chem:PS_junction":    "PS at a wing/DNA boundary",
    "chem:PS_run":         "longest unbroken run of PS",
    "chem:PS_terminal5":   "PS among the first three linkages",
    "chem:PS_terminal3":   "PS among the last three linkages",
    "protein:PS_adjacent_A": "PS weighted by flanking A",
    "protein:PS_adjacent_C": "PS weighted by flanking C",
    "protein:PS_adjacent_G": "PS weighted by flanking G",
    "protein:PS_adjacent_T": "PS weighted by flanking T",
    "protein:wing_PS_A":   "PS weighted by flanking A, wings only",
    "protein:wing_PS_C":   "PS weighted by flanking C, wings only",
    "protein:wing_PS_G":   "PS weighted by flanking G, wings only",
    "protein:wing_PS_T":   "PS weighted by flanking T, wings only",
}


def _rows(pairs, width=38):
    return [f"  {n[:width]:<{width}} {c:+9.4f}" for n, c in pairs]


def render(state):
    st = state.get("state", state) if isinstance(state, dict) else state
    names = list(st["names"])
    coef = np.asarray(st["coef"], dtype=float)
    out = [f"Ridge on centred features, blended with additive response curves.",
           f"LOWER tox is better: a POSITIVE coefficient makes the molecule worse.",
           f"intercept {float(st['intercept']):+.4f}   "
           f"curve_weight {float(st.get('curve_weight') or 0):.4f}   "
           f"{len(names)} fitted features"]
    nz = int(np.count_nonzero(coef))
    out.append(f"{nz} of {len(coef)} coefficients are non-zero; "
               f"|coef| range {np.abs(coef).min():.4g} to {np.abs(coef).max():.4g}")

    # --- the placement channel, in full -------------------------------------------------
    ps = [(n, coef[i]) for i, n in enumerate(names) if n in PS_LEGEND]
    if ps:
        out += ["", "LINKAGE PLACEMENT -- every feature that reads the per-linkage PS vector.",
                "These are the only route by which WHERE a linkage sits reaches the score;",
                "every other feature in the model is blind to the backbone's arrangement.",
                f"  {'feature':<38} {'coef':>9}   reads"]
        for n, c in sorted(ps, key=lambda t: -abs(t[1])):
            out.append(f"  {n[:38]:<38} {c:+9.4f}   {PS_LEGEND[n]}")

    # --- everything else, by family -----------------------------------------------------
    fams = {}
    for i, n in enumerate(names):
        fams.setdefault(n.split(":", 1)[0], []).append((n, coef[i]))
    out += ["", "ALL FEATURES BY FAMILY (largest |coef| first)"]
    for fam in sorted(fams, key=lambda f: -max(abs(c) for _, c in fams[f])):
        pairs = sorted(fams[fam], key=lambda t: -abs(t[1]))
        shown = pairs if len(pairs) <= FAMILY_TOP else pairs[:TOP]
        out.append(f"\n{fam}  ({len(pairs)} features"
                   + ("" if len(pairs) <= FAMILY_TOP else f", {len(shown)} shown") + ")")
        out += _rows(shown)

    curves = st.get("curves")
    if curves:
        out += ["", f"Additive response curves on {len(curves)} features, weight "
                    f"{float(st.get('curve_weight') or 0):.4f}: "
                    + ", ".join(sorted(map(str, curves))[:8])]
    return "\n".join(out)
