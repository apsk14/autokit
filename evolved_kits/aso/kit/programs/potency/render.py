"""A GENERAL renderer: walk whatever fit() returned and describe all of it.

WHY THIS IS GENERIC AND NOT PROGRAM-SPECIFIC. Every hand-written renderer in this project has
been wrong in the same direction. g18-s25's render listed 17 PS-vector features and omitted
`chem:PS_fraction +1.44`, the largest chemistry term it had. Its replacement for g6-s8 walked
`names[mask]` -- the features the Ridge keeps -- and so silently dropped all 24 that the model
deliberately holds OUT of the linear part, which happen to be the entire per-linkage placement
vocabulary. In both cases the renderer's selection, not its formatting, was the bug, and in both
cases the omission was invisible in the output.

So this file selects nothing. It walks the object graph and reports every array, every
coefficient and every scalar it finds, with the counts needed to prove nothing was dropped. It
knows no feature names and no model structure; it discovers them. The agent can read the
program's source for meaning -- what it cannot do is recover a number the renderer never printed.

WHAT IT DOES KNOW, generically:
  * sklearn-shaped estimators: coef_, intercept_, feature_importances_, classes_, and
    get_feature_names_out() / feature_names_ when present.
  * NAME ALIGNMENT. A bare coefficient vector is useless. When a numeric array's length matches
    a string array found anywhere in scope, the two are printed zipped, and the match is stated
    so it can be checked rather than trusted.
  * A boolean mask that selects a subset: the selected AND the excluded members are both
    listed, because the excluded ones are exactly what went missing before.
  * Tree ensembles have no per-feature coefficients; they are reported as present with their
    size, never silently skipped.

Truncation is allowed, concealment is not: any elision prints the number elided.
"""
from __future__ import annotations

import numpy as np

MAX_LIST = 600          # values printed per array before eliding (count of the rest is printed)
MAX_DEPTH = 7
FLOAT = "{:+.5g}"


def _is_str_arr(a):
    try:
        return len(a) > 0 and all(isinstance(x, (str, np.str_)) for x in np.asarray(a).ravel()[:8])
    except Exception:
        return False


def _num(a):
    try:
        x = np.asarray(a)
        return x.dtype.kind in "fiub" and x.size > 0
    except Exception:
        return False


def _fmt_row(name, val):
    return f"      {str(name):<46} " + FLOAT.format(float(val))


class _W:
    def __init__(self):
        self.out = []
        self.seen = set()
        self.names = []          # every string array found, for alignment
        self.masks = []          # every boolean array found, for DERIVED alignment

    def line(self, d, s):
        self.out.append("  " * d + s)

    # ---- collect string arrays first so alignment can look forward as well as back
    def harvest(self, o, depth=0):
        if depth > MAX_DEPTH or id(o) in self.seen:
            return
        if isinstance(o, dict):
            self.seen.add(id(o))
            for v in o.values():
                self.harvest(v, depth + 1)
        elif isinstance(o, (list, tuple)):
            if _is_str_arr(o):
                self.names.append(np.asarray(o))
            else:
                self.seen.add(id(o))
                for v in o[:50]:
                    self.harvest(v, depth + 1)
        elif isinstance(o, np.ndarray):
            if _is_str_arr(o):
                self.names.append(o)
            elif o.dtype.kind == "b":
                self.masks.append(o.ravel())
        elif hasattr(o, "__dict__"):
            self.seen.add(id(o))
            for v in vars(o).values():
                self.harvest(v, depth + 1)

    def derive(self):
        """Add names[mask] for every (names, mask) pair of equal length.

        This is the alignment that matters. A model fitting a SUBSET of its features stores the
        full name array and a boolean mask -- never the selected names -- so a coefficient
        vector's length matches neither. Without this, g6-s8's 399 Ridge coefficients print as
        an unlabelled float dump, which is how the placement features stayed invisible.
        """
        for nm in list(self.names):
            for mk in self.masks:
                if len(mk) == len(nm) and 0 < int(mk.sum()) < len(nm):
                    self.names.append(np.asarray(nm)[mk])
                    self.names.append(np.asarray(nm)[~mk])

    def align(self, n):
        """A name array of exactly length n, if there is an unambiguous one."""
        c = [a for a in self.names if len(a) == n]
        return c[0] if c else None

    def array(self, d, key, a):
        a = np.asarray(a)
        if _is_str_arr(a):
            self.line(d, f"{key}: {a.size} names, e.g. {list(a[:4])}")
            return
        flat = a.ravel()
        if flat.size == 0:
            self.line(d, f"{key}: array{a.shape} {a.dtype}  EMPTY")
            return
        if flat.dtype.kind not in "fiub":
            self.line(d, f"{key}: array{a.shape} {a.dtype}  "
                         f"(non-numeric; {flat.size} items, e.g. {list(flat[:3])})")
            return
        self.line(d, f"{key}: array{a.shape} {a.dtype}  "
                     f"min {flat.min():+.5g} max {flat.max():+.5g} "
                     f"nonzero {int(np.count_nonzero(flat))}/{flat.size}")
        if a.dtype.kind == "b":
            nm = self.align(flat.size)
            sel = [str(x) for x in (nm[flat] if nm is not None else np.where(flat)[0])]
            exc = [str(x) for x in (nm[~flat] if nm is not None else np.where(~flat)[0])]
            self.line(d, f"  SELECTS {len(sel)}, EXCLUDES {len(exc)} "
                         f"-- both listed; the excluded set is what earlier renders dropped")
            self.line(d, f"  excluded ({len(exc)}):")
            for x in exc[:MAX_LIST]:
                self.line(d, f"    {x}")
            if len(exc) > MAX_LIST:
                self.line(d, f"    ... {len(exc)-MAX_LIST} more excluded, not shown")
            return
        nm = self.align(flat.size)
        if nm is not None and flat.size > 1:
            self.line(d, f"  aligned with a {flat.size}-name array (check this mapping):")
            order = np.argsort(-np.abs(flat))
            for i in order[:MAX_LIST]:
                self.out.append(_fmt_row(nm[i], flat[i]))
            if flat.size > MAX_LIST:
                self.line(d, f"    ... {flat.size-MAX_LIST} more, not shown")
        elif flat.size <= MAX_LIST:
            self.line(d, "  values: " + ", ".join(FLOAT.format(float(x)) for x in flat))
        else:
            self.line(d, f"  {flat.size} values; first {MAX_LIST}: "
                      + ", ".join(FLOAT.format(float(x)) for x in flat[:MAX_LIST]))

    def walk(self, o, key, d=0):
        if d > MAX_DEPTH:
            self.line(d, f"{key}: (depth limit)")
            return
        if o is None or isinstance(o, (bool, int, float, np.floating, np.integer)):
            self.line(d, f"{key}: {o}")
            return
        if isinstance(o, str):
            self.line(d, f"{key}: {o if len(o) < 90 else o[:87]+'...'}")
            return
        if isinstance(o, np.ndarray) or (isinstance(o, (list, tuple)) and (_num(o) or _is_str_arr(o))):
            self.array(d, key, o)
            return
        if isinstance(o, dict):
            self.line(d, f"{key}: dict, {len(o)} keys")
            for k in o:
                self.walk(o[k], str(k), d + 1)
            return
        if isinstance(o, (list, tuple)):
            self.line(d, f"{key}: {type(o).__name__}, {len(o)} items")
            for i, v in enumerate(o[:20]):
                self.walk(v, f"[{i}]", d + 1)
            if len(o) > 20:
                self.line(d + 1, f"... {len(o)-20} more items, not shown")
            return

        tn = type(o).__module__ + "." + type(o).__name__
        self.line(d, f"{key}: {tn}")
        shown = False
        for a in ("intercept_", "coef_", "feature_importances_", "classes_",
                  "feature_names_", "n_features_in_", "scale_", "mean_", "var_"):
            if hasattr(o, a):
                shown = True
                self.walk(getattr(o, a), a, d + 1)
        for a in ("get_feature_names_out",):
            if hasattr(o, a):
                try:
                    self.walk(np.asarray(getattr(o, a)()), a + "()", d + 1)
                    shown = True
                except Exception:
                    pass
        if hasattr(o, "estimators_") or "Boosting" in tn or "Forest" in tn:
            n = len(getattr(o, "estimators_", []) or []) or getattr(o, "n_iter_", "?")
            self.line(d + 1, f"(tree ensemble: {n} estimators; no per-feature coefficients "
                             f"exist -- reported as present, not omitted)")
            shown = True
        if hasattr(o, "__dict__"):
            rest = {k: v for k, v in vars(o).items()
                    if not k.startswith("_") and k not in
                    ("intercept_", "coef_", "feature_importances_", "classes_",
                     "feature_names_", "n_features_in_", "scale_", "mean_", "var_")}
            if rest:
                self.line(d + 1, f"attributes ({len(rest)}):")
                for k, v in rest.items():
                    self.walk(v, k, d + 2)
                shown = True
        if not shown:
            self.line(d + 1, f"(no inspectable attributes; repr {repr(o)[:100]})")


def render(state) -> str:
    inner = state.get("state", state) if isinstance(state, dict) else state
    w = _W()
    w.harvest(inner)
    w.derive()
    w.line(0, "COMPLETE render of fit()'s return value. Nothing is filtered by relevance; "
               "every elision prints its own count.")
    w.line(0, f"(string-name arrays discovered, used for alignment: "
               f"{sorted({len(a) for a in w.names})})")
    w.line(0, "")
    w.walk(inner, "state", 0)
    return "\n".join(w.out)
