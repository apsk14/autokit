"""Local nucleation and cleavage geometry for an antiparallel gapmer duplex.

Averages alone do not distinguish a single accessible seed from scattered open
bases. Log-probability summaries are *independent-base opening proxies*, not
joint probabilities from the partition function. All positions here follow the
RNA strand; the ASO's modified wings and DNA gap must therefore be reversed.
"""
import numpy as np
from itertools import groupby


def nucleation_features(aso, sugars, window, offset, folded, probabilities, cleavage):
    def vector(value):
        try:
            x = np.asarray([] if value is None else value, dtype=float)
            return x if x.ndim == 1 else np.array([])
        except (TypeError, ValueError):
            return np.array([])
    n = len(aso)
    f = {}
    p = vector(probabilities)
    p = np.clip(p, 1e-6, 1.)
    dna = np.asarray([s == 'DNA' for s in sugars[:n]][::-1], dtype=bool)
    regions = {'site': (p, [p])}
    for label, mask in [('gap', dna), ('wings', ~dna)]:
        if len(p) == len(mask) == n:
            ix = np.flatnonzero(mask)
            chunks = [p[part] for part in np.split(ix, np.flatnonzero(np.diff(ix) > 1)+1) if len(part)]
            regions[label] = (p[mask], chunks)
        else:
            regions[label] = (np.array([]), [])
    for region, (values, chunks) in regions.items():
        prefix = 'nucleation_' + region + '_'
        quantiles = np.quantile(values, (.1, .25, .5, .75, .9)) if len(values) else [np.nan]*5
        for q, value in zip((10, 25, 50, 75, 90), quantiles):
            f[prefix + 'q' + str(q)] = float(value)
        for cutoff in (.1, .5):
            f[prefix + 'run' + str(cutoff)] = max((len(list(g)) for chunk in chunks for v,g in groupby(chunk > cutoff) if v), default=0) if len(values) else np.nan
        for k in (3, 5, 7):
            seeds = [np.convolve(np.log(chunk), np.ones(k), mode='valid') for chunk in chunks if len(chunk) >= k]
            logs = np.concatenate(seeds) if seeds else np.array([])
            f[prefix + 'seed_cost' + str(k)] = float(-np.max(logs)) if len(logs) else np.nan
            f[prefix + 'seed_mass' + str(k)] = float(np.logaddexp.reduce(logs) - np.log(len(logs))) if len(logs) else np.nan
    f['nucleation_end_asymmetry'] = float(np.mean(p[:4]) - np.mean(p[-4:])) if len(p) >= 8 else np.nan
    # Local sequence / structure outside the complementary site can influence
    # invasion without being a property of the oligo's own composition.
    w = str(window or '').upper().replace('T', 'U')
    pu = vector((folded or {}).get('per_base_unpaired_prob'))
    ent = vector((folded or {}).get('per_base_entropy'))
    for side in ('upstream', 'downstream'):
        for k in (10, 30):
            a,b = (max(0,offset-k),offset) if side == 'upstream' else (offset+n,min(len(w),offset+n+k))
            seq = w[a:b]
            prefix = 'flank_' + side + str(k) + '_'
            for base in ('A','C','G','U'):
                f[prefix + base] = seq.count(base) / len(seq) if seq else np.nan
            vals = pu[a:b]
            f[prefix+'pu'] = float(np.mean(vals)) if len(vals) else np.nan
    vals = ent[offset:offset+n]
    f['nucleation_site_entropy'] = float(np.mean(vals)) if len(vals) else np.nan
    c = vector(cleavage)
    # cleavability[i] describes the bond 3' of RNA base i, so both
    # corresponding sugars must be DNA (including interrupted-gap designs).
    gap_bond = dna & np.r_[dna[1:], False] if len(dna) else dna
    valid = gap_bond & np.isfinite(c) if len(c) == len(dna) == n else np.zeros(0, dtype=bool)
    cv = c[valid] if len(valid) else np.array([])
    for q in (.25, .5, .75):
        f['cleavage_q'+str(int(q*100))] = float(np.quantile(cv,q)) if len(cv) else np.nan
    f['cleavage_std'] = float(np.std(cv)) if len(cv) else np.nan
    if len(p) == n and np.any(valid):
        # More negative cleavage preference means faster cleavage. Accessibility
        # weights retain that sign; a modified wing never contributes.
        weights = p[valid]
        f['cleavage_accessible_mean'] = float(np.sum(c[valid]*weights) / max(np.sum(weights),1e-6))
    else:
        f['cleavage_accessible_mean'] = np.nan
    return f
