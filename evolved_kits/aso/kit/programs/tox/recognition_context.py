"""Oriented dinucleotide presentation relative to gap/wing boundaries.

A dimer at a DNA-gap edge need not have the same recognition context as one in
its middle or in a modified wing. Counts use real bonds only and never join the
two disconnected wings. These are recognition hypotheses, not measured affinity.
"""
from functools import lru_cache
from itertools import product

DIMERS = tuple(map(''.join, product('ACGT', repeat=2)))


@lru_cache(maxsize=20000)
def describe(seq, sugars):
    seq = str(seq or '').upper().replace('U', 'T')
    n = len(seq)
    sugars = tuple(sugars[:n]) + ('DNA',) * max(0, n-len(sugars))
    gap = [i for i, sugar in enumerate(sugars) if sugar == 'DNA']
    lo, hi = (min(gap), max(gap)+1) if gap else (n//2, n//2)
    segments = {'gap_first': seq[lo:min(hi, lo+4)],
                'gap_middle': seq[min(hi, lo+3):max(lo, hi-3)],
                'gap_last': seq[max(lo, hi-4):hi],
                'wing5': seq[:lo], 'wing3': seq[hi:]}
    features = {}
    for region, segment in segments.items():
        for mer in DIMERS:
            features['localpair:'+region+'_'+mer] = float(sum(
                segment[i:i+2] == mer for i in range(len(segment)-1)))
    return features
