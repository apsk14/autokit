"""Chemistry-aware thermodynamics for an ASO — the LOCKED-IN thermo params.

`dGint` is now the chemistry-aware ASO:target DUPLEX free energy (ΔG37) computed via nn_tm
(Sugimoto DNA:RNA hybrid for DNA-gap doublets + Kierzek 2'-OMe for modified wings + Wang PS
backbone increment). This replaces the old ViennaRNA `RNA.duplexfold` value, which used RNA:RNA
parameters and overestimated a DNA-gapmer's binding by ~2x (validated against OligoWalk).

Because the on-target duplex is the ASO's perfect complement, dGint is CONTEXT-FREE (intrinsic duplex
stability) — which also removes the old ±50-vs-±150 context inconsistency. Target ACCESSIBILITY is a
separate signal, carried by the struct_* features (partition function, ±150).

`aso_mfe` / `aso_paired_frac` are the ASO self-fold (competing self-structure), via ViennaRNA.

Used by BOTH the batch precompute (thermo_precompute) and the fresh single-ASO path (searcher's
feature_compute). Pass the per-position `sugars` + per-linkage `backbone` (from the dataset's
sugar_mods/backbone_mods, or the target card's aso_chemistry); if absent, defaults to a 3-10-3 cEt
gapmer with a full PS backbone (the standard gapmer used here).
"""
from __future__ import annotations

from aso_learn import nn_tm

_MOD_SUGARS = {"CET", "MOE", "LNA", "OME", "2OME", "2'OME", "2'-OME", "BNA", "ENA"}


def _resolve_chemistry(aso_len: int, sugars, backbone):
    """-> (sugars_for_nn_tm['DNA'|'OME'] len n, ps_linkages[bool] len n-1). Falls back to a 3-10-3
    cEt gapmer + full PS when chemistry metadata is missing or length-mismatched."""
    n = aso_len
    if sugars and len(sugars) == n:
        sug = ["OME" if str(s).upper() in _MOD_SUGARS else "DNA" for s in sugars]
    else:
        w = min(3, n // 2)                                   # 3-nt modified wings (or shorter for tiny ASOs)
        sug = ["OME"] * w + ["DNA"] * (n - 2 * w) + ["OME"] * w
    if backbone and len(backbone) >= n - 1:
        ps = [str(backbone[i]).upper() == "PS" for i in range(n - 1)]
    else:
        ps = [True] * (n - 1)                                # full PS backbone (gapmer default)
    return sug, ps


def compute_thermo(aso: str, sugars=None, backbone=None) -> dict:
    """Chemistry-aware thermo for one ASO. Returns {dGint, aso_mfe, aso_paired_frac}."""
    seq = str(aso).upper().replace("T", "U")
    n = len(seq)
    if n < 2:
        return {"dGint": 0.0, "aso_mfe": 0.0, "aso_paired_frac": 0.0}
    sug, ps = _resolve_chemistry(n, sugars, backbone)
    dGint = float(nn_tm.duplex_dg37(seq, sug, ps))           # chemistry-aware hybrid duplex ΔG37
    try:                                                     # ASO self-fold (competing self-structure)
        import RNA
        st, mfe = RNA.fold(seq)
        paired = (st.count("(") + st.count(")")) / len(st) if st else 0.0
    except Exception:
        mfe, paired = 0.0, 0.0
    return {"dGint": round(dGint, 3), "aso_mfe": round(float(mfe), 3),
            "aso_paired_frac": round(float(paired), 3)}


if __name__ == "__main__":
    demo = "GGUAUAUUUGUGGUUG"
    print("3-10-3 cEt gapmer (default):", compute_thermo(demo))
    print("explicit all-DNA/PO       :", compute_thermo(demo, ["DNA"] * 16, ["PO"] * 15))
