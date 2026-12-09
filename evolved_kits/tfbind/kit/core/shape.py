"""DNA shape features from the DNAshape pentamer query table.

A reimplementation of DNAshapeR's lookup in numpy, over the table vendored by
`scripts/build_shape_table.py` into `priors/dnashape_pentamers.csv`. See
`priors/dnashape_PROVENANCE.json` for why the table is admissible and which of
its columns are deliberately excluded.

Two facts about the table drive the code:

1. It is **reverse-complement collapsed**: 512 of the 1024 pentamers are stored,
   one per RC pair (no pentamer of odd length is its own RC). A miss is retried
   on the reverse complement, and the values transform:
       MGW, ProT, EP   unchanged         (Shear and Buckle would negate)
       Roll, HelT      indices 1 <-> 2   (Shift and Tilt would also negate)
   Transcribed from DNAshapeR `src/prediction.cpp`, which branches on a
   per-pentamer status of 1 (direct hit) or 2 (hit via RC).

2. Shape at position i needs the pentamer centred at i, so the **two terminal
   base pairs have no value** (and the first and last steps likewise). DNAshapeR
   emits NA there. For an 8-mer that would leave only 4 of 8 positions defined.

`ends="marginal"` is our answer to (2) and is the default here. Where the label
is a PBM E-score it is pooled over the 32 de Bruijn probes containing
that 8-mer -- each with different neighbouring bases -- so the measured quantity
is already an average over flanking contexts. Averaging the table over the
unobserved flanks is therefore the matching estimator, not an approximation we
are forced into, and it fills in all 8 positions. `ends="nan"` reproduces
DNAshapeR exactly and is what the golden-file test checks.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

PRIOR_DIR = Path(__file__).resolve().parent.parent / "priors"
TABLE_CSV = PRIOR_DIR / "dnashape_pentamers.csv"

ALPHABET = "ACGT"
BP_FEATURES = ("MGW", "ProT", "EP")          # per base pair
STEP_FEATURES = ("Roll", "HelT")             # per base-pair step
FEATURES = BP_FEATURES + STEP_FEATURES


def _digits_to_index(d: np.ndarray) -> np.ndarray:
    """(..., 5) base digits -> pentamer index in 0..1023, base-4 big-endian."""
    return (d * (4 ** np.arange(d.shape[-1] - 1, -1, -1))).sum(axis=-1)


@lru_cache(maxsize=1)
def _tables():
    """Expand the 512 stored rows to a dense (1024, n_feature) array per feature.

    Returns {feature: array}, where step features have shape (1024, 2) holding
    the two central-step values and base-pair features have shape (1024,).
    """
    import csv
    rows = list(csv.DictReader(TABLE_CSV.open()))
    lut = {c: i for i, c in enumerate(ALPHABET)}
    bp = {f: np.full(1024, np.nan) for f in BP_FEATURES}
    step = {f: np.full((1024, 2), np.nan) for f in STEP_FEATURES}

    for r in rows:
        p = r["pentamer"]
        if not set(p) <= set(ALPHABET):
            continue                      # methylated variants (M/Q); unused here
        d = np.array([lut[c] for c in p])
        i = int(_digits_to_index(d))
        j = int(_digits_to_index(3 - d[::-1]))        # reverse complement
        for f in BP_FEATURES:
            v = float(r[f])
            bp[f][i] = bp[f][j] = v                   # unchanged under RC
        for f in STEP_FEATURES:
            v1, v2 = float(r[f + "1"]), float(r[f + "2"])
            step[f][i] = (v1, v2)
            step[f][j] = (v2, v1)                     # indices swap under RC
    for f in BP_FEATURES:
        assert np.isfinite(bp[f]).all(), f"{f}: table does not cover all 1024 pentamers"
    for f in STEP_FEATURES:
        assert np.isfinite(step[f]).all(), f"{f}: table does not cover all 1024 pentamers"
    return bp, step


def _pentamer_indices(digits: np.ndarray) -> np.ndarray:
    """(n, L) -> (n, L-4) index of the pentamer centred at each interior position."""
    n, L = digits.shape
    if L < 5:
        raise ValueError(f"need at least 5 positions for a pentamer, got {L}")
    windows = np.stack([digits[:, i:i + 5] for i in range(L - 4)], axis=1)
    return _digits_to_index(windows)


def bp_feature(digits: np.ndarray, feature: str, ends: str = "marginal") -> np.ndarray:
    """Per-base-pair shape feature. Returns (n, L).

    ends="nan"      positions 0,1 and L-2,L-1 are NaN (DNAshapeR's behaviour)
    ends="marginal" those positions average the table over the unobserved flanks
    """
    bp, _ = _tables()
    table = bp[feature]
    n, L = digits.shape
    out = np.full((n, L), np.nan)
    out[:, 2:L - 2] = table[_pentamer_indices(digits)]
    if ends == "marginal":
        for pos in (0, 1, L - 2, L - 1):
            out[:, pos] = _marginal_bp(digits, pos, table)
    elif ends != "nan":
        raise ValueError(f"ends must be 'marginal' or 'nan', got {ends!r}")
    return out


def _marginal_bp(digits: np.ndarray, pos: int, table: np.ndarray) -> np.ndarray:
    """Average `table` over all flank completions of the pentamer centred at pos.

    The pentamer spans pos-2 .. pos+2; positions outside [0, L) are unobserved
    and averaged over uniformly (4 values each).
    """
    n, L = digits.shape
    span = range(pos - 2, pos + 3)
    known = [(k, p) for k, p in enumerate(span) if 0 <= p < L]
    missing = [k for k, p in enumerate(span) if not (0 <= p < L)]
    # every completion of the missing slots, as (4**m, m) digit tuples
    grids = np.stack(np.meshgrid(*[np.arange(4)] * len(missing), indexing="ij"), -1)
    completions = grids.reshape(-1, len(missing))
    pent = np.zeros((n, completions.shape[0], 5), dtype=np.int64)
    for k, p in known:
        pent[:, :, k] = digits[:, p][:, None]
    for c, k in enumerate(missing):
        pent[:, :, k] = completions[:, c][None, :]
    return table[_digits_to_index(pent)].mean(axis=1)


def step_feature(digits: np.ndarray, feature: str, ends: str = "marginal") -> np.ndarray:
    """Per-base-pair-step shape feature. Returns (n, L-1).

    Interior steps average the two pentamers that cover them, matching
    DNAshapeR's `predict_step_parameters`.
    """
    _, step = _tables()
    table = step[feature]
    n, L = digits.shape
    idx = _pentamer_indices(digits)                 # (n, L-4)
    vals = table[idx]                               # (n, L-4, 2)
    out = np.full((n, L - 1), np.nan)
    # step s (between positions s and s+1) is covered by pentamer s-2 as its
    # second central step and by pentamer s-1 as its first.
    for s in range(1, L - 2):
        contrib = []
        if 0 <= s - 1 <= L - 5:
            contrib.append(vals[:, s - 1, 0])
        if 0 <= s - 2 <= L - 5:
            contrib.append(vals[:, s - 2, 1])
        out[:, s] = np.mean(contrib, axis=0)
    if ends == "marginal":
        for s in (0, L - 2):
            out[:, s] = _marginal_step(digits, s, table)
    elif ends != "nan":
        raise ValueError(f"ends must be 'marginal' or 'nan', got {ends!r}")
    return out


def _marginal_step(digits: np.ndarray, s: int, table: np.ndarray) -> np.ndarray:
    """Marginalise a terminal step over unobserved flanks, averaging both
    pentamer registers that would cover it."""
    n, L = digits.shape
    acc = []
    for start, col in ((s - 1, 0), (s - 2, 1)):
        span = range(start, start + 5)
        known = [(k, p) for k, p in enumerate(span) if 0 <= p < L]
        missing = [k for k, p in enumerate(span) if not (0 <= p < L)]
        if not missing:
            acc.append(table[_digits_to_index(digits[:, start:start + 5]), col])
            continue
        grids = np.stack(np.meshgrid(*[np.arange(4)] * len(missing), indexing="ij"), -1)
        comp = grids.reshape(-1, len(missing))
        pent = np.zeros((n, comp.shape[0], 5), dtype=np.int64)
        for k, p in known:
            pent[:, :, k] = digits[:, p][:, None]
        for c, k in enumerate(missing):
            pent[:, :, k] = comp[:, c][None, :]
        acc.append(table[_digits_to_index(pent), col].mean(axis=1))
    return np.mean(acc, axis=0)


def shape_features(digits: np.ndarray, ends: str = "marginal") -> dict:
    """All five features for (n, L) digit sequences, as a dict of arrays."""
    out = {f: bp_feature(digits, f, ends) for f in BP_FEATURES}
    out.update({f: step_feature(digits, f, ends) for f in STEP_FEATURES})
    return out


def shape_matrix(digits: np.ndarray, ends: str = "marginal") -> np.ndarray:
    """All five features concatenated into one (n, 5L-2) design matrix."""
    f = shape_features(digits, ends)
    return np.concatenate([f[k] for k in FEATURES], axis=1)
