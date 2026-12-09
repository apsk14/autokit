"""The base grammar PLUS the gap-PS lock, as a wrapper (canonical task untouched).

A linkage is INTERIOR-GAP only when BOTH flanking positions are gap positions. For a
5-10-5 20-mer that is linkages 5..13 (nine of them); linkages 4 and 14 are the
MOE-wing/DNA-gap JUNCTIONS and are NOT interior gap. Locking the junctions as well was
measured to make the reference's standing 1.7x WORSE, so they stay free here.

Justification for the lock is wet-lab, not convention: Tran 2022 (Nat Med 28:117) removed
6 PS at MOE-flanked wing-interior positions with no cost to potency or 20-week durability,
while removing the 2 PS at the wing/gap junctions dropped knockdown ~80% -> ~25%
(corroborated by Moazami 2024).
"""
import os as _os, sys as _sys
_SEARCH = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _SEARCH not in _sys.path:
    _sys.path.insert(0, _SEARCH)

import grammar as _T
from grammar import *            # noqa: F401,F403  constants, Cand, exon_of, seed_sites, EXONS
from grammar import _err as _base_err   # noqa: F401


import os as _os

SYMMETRIC = _os.environ.get("SDGAP_SYMMETRIC", "1") == "1"
GAPLOCK   = _os.environ.get("SDGAP_GAPLOCK",   "1") == "1"
MOE_ONLY  = _os.environ.get("SDGAP_MOE_ONLY",  "0") == "1"
# SDGAP_SYM_BACKBONE enforces mirror-symmetric PS/PO patterns around the molecule's center:
# bb[i] == bb[L-1-i] for every linkage i. Combined with SDGAP_SYMMETRIC (equal wings), this
# constrains the molecule to be chemically symmetric end-to-end. Default off (asymmetric
# backbones allowed). The reference c0822 is backbone-symmetric; many near-miss patterns are
# not, so enforcing this eliminates the known asymmetric "wall" entirely.
SYM_BACKBONE = _os.environ.get("SDGAP_SYM_BACKBONE", "0") == "1"
# SDGAP_SYM_SUGARS enforces mirror-symmetric wing CHEMISTRY: w5[i] == w3[W-1-i]. Combined with
# SYMMETRIC (equal wing lengths) and SYM_BACKBONE, the molecule is fully chemistry-symmetric
# end-to-end. Default off.
SYM_SUGARS = _os.environ.get("SDGAP_SYM_SUGARS", "0") == "1"
SUGARS    = ("MOE",) if MOE_ONLY else None   # None -> use the task's own vocabulary

#: Wing-length bounds, as a TRAINING-SUPPORT constraint of the same kind as the PS-fraction floor
#: already in this grammar. MEASURED on the 135,817-record knockdown corpus (train+val), symmetric
#: gapmers: wings 3/3 are 30.8% of molecules and 5/5 are 68.5% -- 99.3% together. 2/2 is 0.3%, 4/4
#: is 0.3%, and 6/6 is 985 molecules overall and 106 of the ~74,000 20-mers (0.14%), all 106 from a
#: single patent in which 6/6 is WORSE than 5/5 within every screen that holds both (-2, -10, -34
#: points of knockdown). Two independently evolved potency programs put their architecture optimum
#: at OPPOSITE ends of the unrestricted range -- one at the 6/6 ceiling, one at the 2/2 floor, each
#: at >=84% of sites -- because the gate they were selected on is a WITHIN-screen rank and only
#: 1.7% of 20-mer screens contain more than one wing size, so the wing slope is unconstrained by
#: the objective and extrapolates to whichever boundary the grammar allows. Bounding the wings puts
#: the search inside the region the corpus actually covers; it does not pick a wing size.
WING_MIN  = int(_os.environ.get("SDGAP_WING_MIN", "2"))
WING_MAX  = int(_os.environ.get("SDGAP_WING_MAX", "0") or 0) or None


def active_rules():
    """The constraint lines to print in the prompt, so parser and prompt cannot desync."""
    out = []
    if MOE_ONLY:
        out.append("every w5 and w3 position == MOE     cEt is not available in this run")
    if SYMMETRIC:
        out.append("|w5| == |w3|                     the two wings must be the SAME length")
    if WING_MIN > 2 or WING_MAX:
        lo, hi = WING_MIN, (WING_MAX if WING_MAX else "no upper bound")
        out.append(f"{lo} <= |w5|, |w3| <= {hi}".ljust(33) +
                   "wing length is restricted in this run")
    if GAPLOCK:
        out.append("bb[i] == PS for every INTERIOR-GAP linkage i, i.e. |w5| <= i < len-|w3|-1")
    if SYM_BACKBONE:
        # The index example is 0-based, matching bb[0] elsewhere in this prompt, and starts at 0
        # so the convention is unambiguous: an example beginning "1 with 17" reads as 1-based,
        # under which it would be wrong (1-based pairs are 1-19, 2-18, ...).
        out.append("bb[i] == bb[len-2-i] for every linkage i   the backbone must be MIRROR-SYMMETRIC: whatever you set at linkage i must also be set at the mirror linkage (len-2-i). Indices are 0-based, as in bb[0]. For a 20-mer (19 linkages, bb[0]..bb[18]) that pairs linkage 0 with 18, 1 with 17, 2 with 16, 3 with 15, 4 with 14, and so on.")
    if SYM_SUGARS:
        out.append("w5[i] == w3[|W|-1-i] for every wing position i   wing sugars must be MIRROR-SYMMETRIC: w3 must be the REVERSE of w5. E.g. w5=MOE,MOE,cEt,MOE,MOE requires w3=MOE,MOE,cEt,MOE,MOE.")
    return out


def gap_linkages(length, n5, n3):
    """Indices of linkages whose BOTH flanking positions are gap (junctions excluded)."""
    return range(n5, length - n3 - 1)


def _err(msg, want_parent):
    return (None, msg, None) if want_parent else (None, msg)


def parse(*args, **kw):
    want_parent = kw.get("want_parent", False)
    res = _T.parse(*args, **kw)
    c = res[0]
    if c is None:
        return res
    if MOE_ONLY:
        bad_s = sorted({x for x in list(c.w5) + list(c.w3) if x != "MOE"})
        if bad_s:
            return _err(f"only MOE is available as a wing sugar in this run; you used "
                        f"{', '.join(bad_s)}. Every w5 and w3 position must be MOE.",
                        want_parent)
    if SYMMETRIC and len(c.w5) != len(c.w3):
        return _err(f"the two wings must be the same length; you gave |w5|={len(c.w5)} and "
                    f"|w3|={len(c.w3)}. Set both to the same number of sugars.",
                    want_parent)
    for nm, w in (("w5", c.w5), ("w3", c.w3)):
        if len(w) < WING_MIN or (WING_MAX and len(w) > WING_MAX):
            hi = WING_MAX if WING_MAX else "unbounded"
            return _err(f"wing length is restricted to {WING_MIN}..{hi} sugars in this run; "
                        f"|{nm}|={len(w)}. This is a bound of the run, not of the chemistry: the "
                        f"models were fitted on molecules inside that range.", want_parent)
    bad = [i for i in gap_linkages(c.length, len(c.w5), len(c.w3)) if c.bb[i] != "PS"] if GAPLOCK else []
    if bad:
        return _err(f"backbone must be PS at every interior-gap linkage; positions {bad} are PO. "
                    f"For a {len(c.w5)}-{c.gap}-{len(c.w3)} {c.length}-mer the interior-gap "
                    f"linkages are {list(gap_linkages(c.length, len(c.w5), len(c.w3)))}. "
                    "The two wing/gap junctions and the wing linkages remain yours to choose.",
                    want_parent)
    if SYM_BACKBONE:
        Lk = len(c.bb)                           # number of linkages = molecule length - 1
        mismatches = [(i, Lk - 1 - i) for i in range(Lk // 2) if c.bb[i] != c.bb[Lk - 1 - i]]
        if mismatches:
            pairs_str = ", ".join(f"bb[{i}]={c.bb[i]} but bb[{j}]={c.bb[j]}" for i, j in mismatches[:5])
            return _err(f"backbone must be mirror-symmetric: bb[i] == bb[L-2-i] (where L is "
                        f"the molecule length in nucleotides, so for a {c.length}-mer linkage i "
                        f"pairs with linkage {c.length-2}-i). "
                        f"Mismatched pair(s): {pairs_str}"
                        + (f" ...and {len(mismatches)-5} more" if len(mismatches) > 5 else "")
                        + ".", want_parent)
    if SYM_SUGARS:
        W = len(c.w5)
        sug_bad = [(i, W-1-i) for i in range(W) if c.w5[i] != c.w3[W-1-i]]
        if sug_bad:
            pairs_str = ", ".join(f"w5[{i}]={c.w5[i]} but w3[{j}]={c.w3[j]}" for i, j in sug_bad[:5])
            return _err(f"wing sugars must be mirror-symmetric: w5[i] == w3[|W|-1-i] "
                        f"(w3 must be the reverse of w5). Mismatched position(s): {pairs_str}"
                        + (f" ...and {len(sug_bad)-5} more" if len(sug_bad) > 5 else "")
                        + ".", want_parent)
    return res


def n_free_linkages(c):
    """How many linkages the designer actually controls under the lock."""
    return len(c.bb) - len(set(gap_linkages(c.length, len(c.w5), len(c.w3))) | {0, len(c.bb) - 1})
