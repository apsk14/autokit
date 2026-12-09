"""Mechanistic descriptors of a gapmer, independent of other queried molecules.

Binding affinity, competing self-structure, RNA opening and DNA-gap cleavage
are separate processes.  Sequence descriptors let the fit learn residual effects
without identifying a gene, transcript, patent or experimental screen.
"""
from collections import Counter
from itertools import product, groupby
import math
import numpy as np
import core.api as A
from target_context import site_offset, processing_features
from nucleation import nucleation_features

BASES = 'ACGU'
KMERS = [''.join(p) for k in (2, 3) for p in product(BASES, repeat=k)]


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except Exception:
        return None


def number(x):
    try:
        f = float(x)
        return f if math.isfinite(f) else np.nan
    except (TypeError, ValueError):
        return np.nan


def site_probabilities(aso, target, window):
    """Locate the actual complementary site, including end-truncated windows.

    A +/-150 nt window is not centered when it reaches a transcript boundary.
    Prefer the sequence match nearest the coordinate-derived expected offset;
    this also disambiguates repetitive sites without folding a new sequence.
    """
    if not window:
        return call(A.unpaired, aso, target) if target else None
    folded = call(A.fold, window) or {}
    pu = folded.get('per_base_unpaired_prob')
    if pu is None:
        return call(A.unpaired, aso, target)
    n = len(aso)
    expected = site_offset(aso, window, target)
    expected = min(max(0, expected), max(0, len(pu) - n))
    return pu[expected:expected + n]


def features(aso, sugars, backbone, target, condition=None):
    s = str(aso or '').upper().replace('T', 'U')
    n = len(s)
    sugars = list(sugars or ['DNA'] * n)
    backbone = list(backbone or ['PS'] * max(0, n - 1))
    t = target if isinstance(target, dict) else None
    f = {}
    def put(prefix, values, keys):
        values = values if isinstance(values, dict) else {}
        for k in keys:
            f[prefix + k] = number(values.get(k))
    f['length'] = n
    for base in BASES:
        f['fraction_' + base] = s.count(base) / max(n, 1)
        f['run_' + base] = max((len(list(g)) for b, g in groupby(s) if b == base), default=0)
    f['gc'] = (s.count('G') + s.count('C')) / max(n, 1)
    f['entropy'] = -sum(p * math.log(p) for p in (s.count(b) / max(n, 1) for b in BASES) if p)
    for kmer in KMERS:
        k = len(kmer)
        f['kmer_' + kmer] = sum(s[i:i+k] == kmer for i in range(n-k+1)) / max(n-k+1, 1)
    for kind in ('DNA', 'MOE', 'cEt', 'OMe', 'F'):
        f['sugar_' + kind] = sugars.count(kind)
    f['ps_fraction'] = backbone.count('PS') / max(len(backbone), 1)
    dna = [i for i, sugar in enumerate(sugars[:n]) if sugar == 'DNA']
    lo, hi = (min(dna), max(dna)+1) if dna else (n//3, 2*n//3)
    f['gap_start'] = lo
    f['gap_length'] = len(dna)
    f['right_wing'] = n-hi
    for label, seq in [('gap', s[lo:hi]), ('left', s[:lo]), ('right', s[hi:]), ('first5', s[:5]), ('last5', s[-5:])]:
        for b in BASES:
            f[label + '_' + b] = seq.count(b) / max(len(seq), 1)
        for motif in ('GG','CC','AA','UU','CG','GC','GU','UG','CU','UC'):
            f[label + '_' + motif] = sum(seq[i:i+2] == motif for i in range(len(seq)-1)) / max(len(seq)-1, 1)
    # Both end-aligned and gap-aligned positions: chemistries have different wings.
    for label, positions in [('five', range(6)), ('three', range(-6,0)), ('core', range(10))]:
        for j in positions:
            i = lo+j if label == 'core' else (n+j if j < 0 else j)
            b = s[i] if 0 <= i < n and (label != 'core' or i < hi) else ''
            for base in BASES:
                f[f'{label}{j}_{base}'] = float(b == base)
    th = call(A.thermo, s, sugars, backbone) or {}
    put('thermo_', th, ('dGint', 'aso_mfe', 'aso_paired_frac'))
    put('enzyme_', call(A.rnaseh, s, sugars), ('gap_mean','gap_best','gap_n_hot','n_gap_bonds'))
    # wing_mean is intentionally excluded: modified wings cannot recruit RNase H1.
    put('oligo_', call(A.oligoscreen, s), ('dg_duplex','dg_bimolecular','dg_unimolecular','dg_2bp_5p','dg_2bp_3p'))
    reg = (call(A.region, s, t) or {}) if t else {}
    for label, categories in [('exon_intron', ('exonic','intronic')), ('utr_cds', ('CDS', "5'UTR", "3'UTR")), ('substrate', ('pre_mRNA','mature_mRNA','either'))]:
        v = reg.get(label) or (t or {}).get(label)
        for c in categories:
            f[label+'_'+c] = float(v == c)
    f['splice_logdist'] = np.log1p(max(0, number(reg.get('dist_to_splice'))))
    f['relative_position'] = number(reg.get('rel_transcript_pos'))
    w = call(A.window, s, t) if t else None
    f.update(processing_features(s, t))
    p = site_probabilities(s, t, w) if t else None
    try:
        p = np.asarray(p, dtype=float) if p is not None else np.array([])
        p = np.clip(p, 1e-6, 1)
    except Exception:
        p = np.array([])
    f['access_known'] = float(len(p) > 0)
    # Toolkit site probabilities are in RNA order, antiparallel to the ASO.
    for label, vals in [('site', p), ('dna', p[max(0,n-hi):n-lo]), ('fivewing', p[n-lo:]), ('threewing', p[:max(0,n-hi)])]:
        f[label+'_pu_mean'] = float(np.mean(vals)) if len(vals) else np.nan
        f[label+'_pu_min'] = float(np.min(vals)) if len(vals) else np.nan
        f[label+'_opening'] = float(-np.mean(np.log(vals))) if len(vals) else np.nan
        f[label+'_pu_open'] = float(np.mean(vals > .5)) if len(vals) else np.nan
        for k in (3, 5):
            a = np.convolve(vals, np.ones(k)/k, mode='valid') if len(vals) >= k else []
            f[label+f'_seed{k}'] = float(np.max(a)) if len(a) else np.nan
    up, it, rd = {}, {}, {}
    if w:
        up = call(A.rnaup, s, w) or {}
        it = call(A.intarna, s, w) or {}
        rd = call(A.rnaduplex, s, w) or {}
        for b in BASES:
            f['context_'+b] = w.count(b) / max(len(w), 1)
    else:
        for b in BASES:
            f['context_'+b] = np.nan
    put('rnaup_', up, ('dGint','dGu_l','dGu_s','total_energy'))
    put('intarna_', it, ('dg_total','dg_hybrid','dg_opening_target','dg_opening_query','pu_target','pu_query'))
    put('rnaduplex_', rd, ('dg',))
    dg = number(th.get('dGint'))
    f['effective_binding_up'] = dg + number(up.get('dGu_l')) + number(up.get('dGu_s'))
    f['effective_binding_intarna'] = dg + number(it.get('dg_opening_target')) + number(it.get('dg_opening_query'))
    f['dg_per_base'] = dg / max(n,1)
    f['self_vs_binding'] = number(th.get('aso_mfe')) - dg
    off = call(A.off_target, s, (t or {}).get('gene')) or {}
    for k in ('n_hits','n_perfect_matches','n_unique_genes','sum_bitscore','max_bitscore'):
        v = number(off.get(k))
        f['off_'+k] = float(np.log1p(max(0, v))) if np.isfinite(v) else np.nan
    folded = (call(A.fold, w) or {}) if w else {}
    cleavage = call(A.cleavability, A.target_site(s)) if s else None
    f.update(nucleation_features(s, sugars, w, site_offset(s, w, t) if w else 0,
                                folded, p, cleavage))
    return f


def matrix(records, names=None):
    x = None if names is None else np.full((len(records), len(names)), np.nan, dtype=np.float32)
    for i, r in enumerate(records):
        try:
            row = features(r.get('aso'), r.get('sugars'), r.get('backbone'), r.get('target'), r.get('conditions'))
        except Exception:
            row = {}
        if names is None and row:
            names = sorted(row)
            x = np.full((len(records), len(names)), np.nan, dtype=np.float32)
        if x is not None:
            x[i] = [number(row.get(k)) for k in names]
    if x is None:
        return np.empty((len(records),0), dtype=np.float32), []
    return x, names
