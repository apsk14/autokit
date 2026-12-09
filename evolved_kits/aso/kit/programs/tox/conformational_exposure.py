"""Fold-based corrections to regional base exposure.

Count bases predicted to be sequestered by an ensemble fold. Combined with the
existing regional counts, this permits the association of a base to differ when
it is exposed versus paired. RNA partition folds are a proxy, not a physical
model of MOE/DNA or a measured toxicity mechanism. Missing folds contribute zero
correction; missingness itself is deliberately not a predictive feature.
"""
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=20000)
def _pairing(seq):
    """Sequence-only toolkit information; no labels or fitted state are cached."""
    n = len(seq)
    try:
        import core.api as A
        fold = A.fold(seq) or {}
        up = np.asarray(fold.get('per_base_unpaired_prob', []), dtype=float)
        if up.shape == (n,) and np.isfinite(up).all():
            return tuple(1-np.clip(up, 0., 1.))
    except Exception:
        pass
    return (0.,) * n


@lru_cache(maxsize=20000)
def describe(seq, sugars):
    seq = str(seq or '').upper().replace('U', 'T')
    n = len(seq)
    sugars = tuple(sugars[:n]) + ('DNA',) * max(0, n-len(sugars))
    paired = _pairing(seq)
    features = {}
    for region in ('whole', 'gap', 'wing'):
        idx = [i for i, sugar in enumerate(sugars)
               if region == 'whole' or (sugar == 'DNA') == (region == 'gap')]
        for base in 'ACGT':
            features['paired:'+region+'_'+base] = float(sum(
                paired[i] for i in idx if seq[i] == base))
    return features
