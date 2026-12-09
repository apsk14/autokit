"""Target-free, chemistry-local descriptors for ASO injury mechanisms.

Blocks distinguish PS/protein exposure, immune-relevant motifs and sugar-local
base recognition. They describe a molecule, not its intended target. Short
motifs are counted with overlap; no motif crosses the two disconnected wings.
No measurements, transcript lookup or batch statistics are used here. One
optional toolkit fold describes self-pairing; a miss gives zero correction.
Biological pathways remain hypotheses, not causal attributions.
"""
from collections import Counter
from functools import lru_cache
from itertools import product
import numpy as np
from recognition_surfaces import describe as describe_surfaces
from regional_cooperativity import describe as describe_cooperativity
from recognition_context import describe as describe_context
from conformational_exposure import describe as describe_exposure

BASES = 'ACGT'
KMERS = {k: tuple(''.join(p) for p in product(BASES, repeat=k)) for k in (1, 2)}


def _maxrun(seq, alphabet):
    best = run = 0
    for b in seq:
        run = run + 1 if b in alphabet else 0
        best = max(best, run)
    return best


@lru_cache(maxsize=20000)
def describe(seq, sugars, backbone, methyl):
    seq = str(seq or '').upper().replace('U', 'T')
    n = len(seq)
    if not n:
        seq, n = 'N', 1
    sugars = tuple(sugars[:n]) + ('DNA',) * max(0, n - len(sugars))
    backbone = tuple(backbone[:n-1]) + ('PS',) * max(0, n-1-len(backbone))
    methyl = tuple(methyl[:n]) + (0,) * max(0, n-len(methyl))
    gap_idx = [i for i, s in enumerate(sugars) if s == 'DNA']
    lo, hi = (min(gap_idx), max(gap_idx)+1) if gap_idx else (n//2, n//2)
    gap = ''.join(seq[i] for i in gap_idx)
    ps = [float(b == 'PS') for b in backbone]
    f = {}
    def add(block, name, value):
        f[block + ':' + name] = float(value)

    # Backbone protein avidity and protection by modified wings. Placement is
    # explicit: replacing a wing PS is not assumed equivalent to replacing a
    # gap PS, and the two molecular ends need not behave symmetrically.
    add('chem', 'length', n)
    add('chem', 'gap_length', len(gap_idx))
    add('chem', 'wing5_length', lo)
    add('chem', 'wing3_length', n-hi)
    add('chem', 'wing_asymmetry', lo-(n-hi))
    add('chem', 'PS_total', sum(ps))
    add('chem', 'PS_fraction', sum(ps)/max(1,n-1))
    add('chem', 'PS_gap', sum(ps[i] for i in range(n-1) if sugars[i] == sugars[i+1] == 'DNA'))
    add('chem', 'PS_wing5', sum(ps[:lo-1]) if lo else 0)
    add('chem', 'PS_wing3', sum(ps[hi:]))
    add('chem', 'PS_junction', sum(ps[i] for i in range(n-1) if sugars[i] != sugars[i+1]))
    add('chem', 'PS_run', _maxrun(''.join('S' if x else 'O' for x in ps), 'S'))
    add('chem', 'PS_terminal5', sum(ps[:3]))
    add('chem', 'PS_terminal3', sum(ps[-3:]))
    for s in ('DNA', 'MOE', 'cEt', 'OMe', 'F'):
        add('chem', s, sugars.count(s))

    # Immune-relevant motifs distinguish methylated and unmethylated CpG.
    # Motif associations may also reflect protein recognition/composition.
    add('immune', 'm5C', sum(methyl))
    add('immune', 'unmethylated_C', sum(b=='C' and not methyl[i] for i,b in enumerate(seq)))
    for motif in ('CG','TG','CA','TC','GG','GGG','TTTT','GGT','TGC'):
        add('immune', motif, sum(seq[i:i+len(motif)]==motif for i in range(n-len(motif)+1)))
    add('immune', 'unmethylated_CpG', sum(seq[i:i+2]=='CG' and not methyl[i] for i in range(n-1)))
    add('immune', 'methylated_CpG', sum(seq[i:i+2]=='CG' and bool(methyl[i]) for i in range(n-1)))

    # A dinucleotide in the DNA core need not have the same effect in the MOE
    # wings. The global view includes junction motifs; the regional views do
    # not invent a bond between the separated wings.
    for region, segments in (('whole',(seq,)),('gap',(gap,)),
                             ('wing',(seq[:lo],seq[hi:])),
                             ('wing5',(seq[:lo],)),('wing3',(seq[hi:],))):
        for k in (1,2) if region in ('whole','gap','wing') else (1,):
            counts = Counter(t[i:i+k] for t in segments for i in range(len(t)-k+1))
            for mer in KMERS[k]:
                add('seq'+str(k), region+'_'+mer, counts[mer])

    # Local PS/base exposure is a chemistry-by-sequence interaction, not a
    # sequence-only motif. Count half of each neighbouring base per linkage.
    for b in BASES:
        exposed = sum(ps[i]*((seq[i]==b)+(seq[i+1]==b))/2 for i in range(n-1))
        add('protein', 'PS_adjacent_'+b, exposed)
        add('protein', 'wing_PS_'+b, sum(ps[i]*((seq[i]==b)+(seq[i+1]==b))/2 for i in range(n-1) if sugars[i] != 'DNA' or sugars[i+1] != 'DNA'))

    # Coarse polarity is lower variance than an arbitrary long motif. Fine
    # positional contributions are fitted with substantially stronger shrinkage.
    for region, s in (('gap',gap),('wing5',seq[:lo]),('wing3',seq[hi:])):
        for side, t in (('first',s[:len(s)//2]),('last',s[len(s)//2:])):
            for b in BASES:
                add('halves',region+'_'+side+'_'+b,t.count(b))
        for i in range(5 if region=='gap' else 3):
            for side,t in (('first',s),('last',s[::-1])):
                for b in BASES:
                    add('position',region+'_'+side+str(i)+'_'+b,i<len(t) and t[i]==b)
    return f


def record_features(record):
    seq = record.get('aso','')
    sugars = tuple(record.get('sugars') or ())
    backbone = tuple(record.get('backbone') or ())
    methyl = tuple(record.get('m5c') or ())
    # Copy the cached mapping before merging; scoring must never mutate a
    # descriptor shared by another molecule or a previous fit.
    features = dict(describe(seq,sugars,backbone,methyl))
    features.update(describe_surfaces(seq,sugars,backbone))
    features.update(describe_cooperativity(seq,sugars))
    features.update(describe_context(seq,sugars))
    features.update(describe_exposure(seq,sugars))
    return features


def matrix(records, names=None):
    rows = [record_features(r) for r in records]
    if names is None:
        names = tuple(sorted(rows[0])) if rows else ()
    if not rows:
        return np.empty((0,len(names)),dtype=float), names
    x = np.asarray([[row.get(k,0.) for k in names] for row in rows],dtype=float)
    return np.nan_to_num(x), names
