"""Chemistry-aware thermodynamic precompute, CONTENT-KEYED by (ASO, chemistry).

Each ASO's thermo is a pure function of its sequence + per-position chemistry — the duplex ΔG is the
perfect-complement hybrid (context-free) and the self-fold is sequence-only — so the cache is keyed by
CONTENT, not by dataframe row position. This is correct for the context-free design AND fixes a silent
bug: the old positional cache (DataFrame indexed by full-df position) was reindexed by a per-split
*reset* index inside build_screen_bundles, and since the splits are scattered (not contiguous) that
scrambled thermo for ~98% of val/test rows. Keying by (ASO, chemistry) is immune to any index games.

Cache format: dict  (aso_rna, sugars_tuple, backbone_tuple) -> {dGint, aso_mfe, aso_paired_frac}
  dGint            : chemistry-aware ASO:target hybrid duplex ΔG37 (nn_tm — Sugimoto DNA:RNA hybrid +
                     Kierzek 2'-OMe + Wang PS increment; see thermo_v2). Replaces the old RNA:RNA
                     RNA.duplexfold value, which overestimated a DNA-gapmer's binding by ~2x.
  aso_mfe          : ASO self-fold MFE  (the ASO-opening / self-structure term; ViennaRNA)
  aso_paired_frac  : fraction of ASO bases paired in its MFE self-structure

The single-ASO fresh path (searcher/feature_compute) calls thermo_v2.compute_thermo directly, so the
batch cache and the fresh path produce identical numbers by construction.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from aso_learn.paths import CACHE_DIR
from aso_learn.thermo_v2 import compute_thermo

CACHE = CACHE_DIR / ".thermo_cache.pkl"


def norm_aso(aso: str) -> str:
    return str(aso).upper().replace("T", "U")


def thermo_key(aso, sugars, backbone) -> tuple:
    """Content key from an ASO + ALREADY-PARSED per-position sugar / per-linkage backbone lists.
    Both build_contexts (consumer) and the batch use the same parse (_parse_chemistry_list), so the
    keys line up exactly."""
    return (norm_aso(aso), tuple(sugars or ()), tuple(backbone or ()))


def _one(args):
    aso, sugars, backbone = args
    return thermo_key(aso, sugars, backbone), compute_thermo(
        aso, list(sugars) or None, list(backbone) or None)


def _unique_combos(df: pd.DataFrame) -> list:
    """-> list of unique (aso, sugars_tuple, backbone_tuple) combos present in df."""
    from aso_learn.feature_context import _parse_chemistry_list
    asos = df["aso_sequence_5_to_3"].astype(str).tolist()
    sgs = df.get("sugar_mods", pd.Series([""] * len(df))).tolist()
    bbs = df.get("backbone_mods", pd.Series([""] * len(df))).tolist()
    combos = {}
    for aso, sg, bb in zip(asos, sgs, bbs):
        sug = tuple(_parse_chemistry_list(sg))
        bak = tuple(_parse_chemistry_list(bb))
        combos[(norm_aso(aso), sug, bak)] = (aso, sug, bak)
    return list(combos.values())


def load_lookup() -> dict:
    return pd.read_pickle(CACHE) if CACHE.exists() else {}


def precompute(df: pd.DataFrame, n_workers: int = 12, force: bool = False) -> dict:
    """Compute chemistry-aware thermo for every unique (ASO, chemistry) combo in df; cache the dict."""
    if CACHE.exists() and not force:
        return load_lookup()
    combos = _unique_combos(df)
    from multiprocessing import Pool
    with Pool(n_workers) as pool:
        results = pool.map(_one, combos, chunksize=200)
    lookup = dict(results)
    pd.to_pickle(lookup, CACHE)
    return lookup


def thermo_frame(df: pd.DataFrame,
                 cols=("dGint", "aso_mfe", "aso_paired_frac")) -> pd.DataFrame:
    """DataFrame of thermo `cols` aligned to df.index, looked up by (ASO, chemistry) content.
    (Replaces the old `read_pickle(CACHE).reindex(df.index)` positional pattern.)"""
    from aso_learn.feature_context import _parse_chemistry_list
    lookup = load_lookup()
    rows = []
    for aso, sg, bb in zip(df["aso_sequence_5_to_3"].astype(str),
                           df.get("sugar_mods", pd.Series([""] * len(df))),
                           df.get("backbone_mods", pd.Series([""] * len(df)))):
        th = lookup.get(thermo_key(aso, _parse_chemistry_list(sg), _parse_chemistry_list(bb)), {})
        rows.append({c: th.get(c, float("nan")) for c in cols})
    return pd.DataFrame(rows, index=df.index)


if __name__ == "__main__":
    import time
    from aso_learn.feature_context import load_exact_split
    df = load_exact_split()
    t0 = time.time()
    lookup = precompute(df, force=True)
    print(f"thermo for {len(lookup)} unique (ASO,chem) combos over {len(df)} rows "
          f"in {time.time()-t0:.0f}s")
    frame = thermo_frame(df)
    print(frame.describe().round(3).to_string())
