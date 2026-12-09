"""Nine low-order interactions between DNA-core and modified-wing composition.

A protein-facing gapmer is not simply a sum of independent core and wing base
counts. This module permits a wing composition to modify the association of
core composition with injury. It describes candidate recognition context, not
measured affinity, a target identity, or an established causal mechanism.
"""
from functools import lru_cache

# Three independent, bounded coordinates for a four-base composition. Using
# contrasts avoids redundant products of all four base fractions (which sum to
# one). The names describe base classes, not fitted toxicity directions.
CONTRASTS = (('purine', 'AG'), ('GC', 'CG'), ('keto', 'GT'))


@lru_cache(maxsize=20000)
def describe(seq, sugars):
    seq = str(seq or '').upper().replace('U', 'T')
    n = len(seq)
    sugars = tuple(sugars[:n]) + ('DNA',) * max(0, n-len(sugars))
    core = ''.join(b for b,s in zip(seq,sugars) if s == 'DNA')
    wings = ''.join(b for b,s in zip(seq,sugars) if s != 'DNA')

    def composition(region):
        # An absent chemical region has no cooperative surface. Composition
        # pools wings but counts no motifs or fictitious bonds between them.
        if not region:
            return (0.,) * len(CONTRASTS)
        return tuple(2*sum(b in alphabet for b in region)/len(region)-1
                     for _,alphabet in CONTRASTS)

    gap_values = composition(core)
    wing_values = composition(wings)
    return {'cooperative:gap_'+gap_name+'_wing_'+wing_name: gap_value*wing_value
            for (gap_name,_),gap_value in zip(CONTRASTS,gap_values)
            for (wing_name,_),wing_value in zip(CONTRASTS,wing_values)}
