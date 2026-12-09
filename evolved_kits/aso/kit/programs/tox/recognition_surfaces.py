"""Bounded, local recognition-surface descriptors for a modified ASO.

Regional composition cannot distinguish diffuse bases from a concentrated
short patch. For each chemical region, measure the strongest 3-, 5-, and
7-base patch, relative to the concentration expected from that region's own
composition. A second view weights every base by its adjacent PS contacts.
These are candidate protein-recognition surfaces, not binding measurements.
"""
from functools import lru_cache
import numpy as np

ALPHABETS = ('A', 'C', 'G', 'T', 'AG', 'CT', 'GT', 'AC')
WIDTHS = (3, 5, 7)


@lru_cache(maxsize=20000)
def describe(seq, sugars, backbone):
    seq = str(seq or '').upper().replace('U', 'T')
    n = len(seq)
    sugars = tuple(sugars[:n]) + ('DNA',) * max(0, n-len(sugars))
    backbone = tuple(backbone[:max(0,n-1)]) + ('PS',) * max(0,n-1-len(backbone))
    gap = [i for i,sugar in enumerate(sugars) if sugar == 'DNA']
    lo,hi = (min(gap),max(gap)+1) if gap else (n//2,n//2)
    # Each PS linkage contributes half a contact to each flanking base. A base
    # flanked by PO has zero contact; a terminal PS base has half a contact.
    contact = np.zeros(n,dtype=float)
    ps = np.array([link == 'PS' for link in backbone],dtype=float)
    if n > 1:
        contact[:-1] += ps/2
        contact[1:] += ps/2
    regions = (('whole',((0,n),)), ('gap',((lo,hi),)),
               ('wing',((0,lo),(hi,n))))
    features = {}
    for region,segments in regions:
        size = sum(b-a for a,b in segments)
        for alphabet in ALPHABETS:
            bases = np.array([base in alphabet for base in seq],dtype=float)
            for block,values in (('cluster',bases),('sulfur_cluster',bases*contact)):
                expected_density = sum(values[a:b].sum() for a,b in segments)/max(1,size)
                for width in WIDTHS:
                    # Never concatenate the disconnected wings or bridge a
                    # chemical-region boundary in a regional feature.
                    patches = [float(values[i:i+width].sum())
                               for a,b in segments for i in range(a,b-width+1)]
                    excess = max(patches)-width*expected_density if patches else 0.
                    features[block+':'+region+'_'+alphabet+'_'+str(width)] = excess
    return features
