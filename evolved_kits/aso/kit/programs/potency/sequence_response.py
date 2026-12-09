"""A shared sequence grammar with chemistry-specific deviations.

RNase H sees the DNA gap, whereas the wings primarily change affinity and
protein interactions. A motif's effect can therefore depend on both its location
and its sugar chemistry. Short, overlapping motifs share evidence across genes;
no target identifiers or measurements are used to construct this representation.

The fitted model minimizes within-screen differences using an implicit centered
sparse matrix. Screen intercepts disappear from the objective and are never
needed when scoring a new molecule. Optional physical descriptors are fitted
jointly, so adding motif resolution need not replace RNA accessibility or binding
physics with a sequence-only surrogate.
"""
from collections import Counter
from itertools import product
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, lsmr

BASES = 'ACGU'
WORDS = {k: [''.join(t) for t in product(BASES, repeat=k)] for k in (1,2,3,4)}


def descriptors(record):
    s = str(record.get('aso') or '').upper().replace('T','U')
    n = len(s)
    sugars = list(record.get('sugars') or ['DNA'] * n)
    sugars = (sugars + ['DNA'] * n)[:n]
    dna = [i for i,c in enumerate(sugars) if c == 'DNA']
    lo, hi = (dna[0], dna[-1]+1) if dna else (n//2,n//2)
    f = {}
    # The chemistry contrast is a molecular property, not a screen identifier.
    def chemistry_contrast(positions):
        modified = max(1, sum(c != 'DNA' for c in positions))
        return (positions.count('cEt') - positions.count('MOE')) / modified
    contrast = chemistry_contrast(sugars)
    five_contrast = chemistry_contrast(sugars[:lo])
    three_contrast = chemistry_contrast(sugars[hi:])
    for region, seq, orders in [('whole',s,(1,2,3,4)),
                                 ('gap',s[lo:hi],(1,2,3)),
                                 ('fivewing',s[:lo],(1,2)),
                                 ('threewing',s[hi:],(1,2))]:
        local_contrast = {'fivewing':five_contrast,'threewing':three_contrast}.get(region,contrast)
        for k in orders:
            denom = max(1,len(seq)-k+1)
            counts = Counter(seq[i:i+k] for i in range(max(0,len(seq)-k+1)))
            for word,c in counts.items():
                if any(b not in BASES for b in word):
                    continue
                key = region+':'+word
                value = c/denom
                f[key] = value
                # Rare 4-mers are shared across chemistries rather than fitting
                # an independent parameter from a handful of observations.
                if k <= 3:
                    f['chem:'+key] = local_contrast * value
    # Adjacent bases have stacking and enzyme-footprint effects that independent
    # single-position coefficients cannot express. Align to each gap boundary
    # as well as to the oligo ends, so variable gap sizes retain their meaning.
    for label,positions in [('five',range(4)), ('three',range(n-5,n-1)),
                             ('gap5',range(lo,min(hi-1,lo+5))),
                             ('gap3',range(max(lo,hi-6),hi-1))]:
        for j,i in enumerate(positions):
            if i < 0 or i+1 >= n:
                continue
            if label.startswith('gap') and (sugars[i]!='DNA' or sugars[i+1]!='DNA'):
                continue
            word = s[i:i+2]
            if all(b in BASES for b in word):
                key = label+str(j)+':'+word
                f[key] = 1.
                f['chem:'+key] = {'five':five_contrast,'three':three_contrast}.get(label,contrast)
    # Spaced pairs distinguish a purine/pyrimidine pattern from homopolymer
    # composition without using long, gene-specific sequence fingerprints.
    for skip in (1,2):
        counts=Counter(s[i]+s[i+skip+1] for i in range(max(0,n-skip-1)))
        for word,c in counts.items():
            if all(b in BASES for b in word):
                f['skip'+str(skip)+':'+word] = c/max(1,n-skip-1)
    return f


def design(records, vocabulary=None):
    # Fixed vocabulary means extraction is independent of batch composition.
    if vocabulary is None:
        keys=[]
        for region,orders in [('whole',(1,2,3,4)),('gap',(1,2,3)),
                              ('fivewing',(1,2)),('threewing',(1,2))]:
            for k in orders:
                for word in WORDS[k]:
                    keys.append(region+':'+word)
                    if k<=3:keys.append('chem:'+region+':'+word)
        for label,size in [('five',4),('three',4),('gap5',5),('gap3',5)]:
            for j in range(size):
                for word in WORDS[2]:
                    keys.extend([label+str(j)+':'+word,'chem:'+label+str(j)+':'+word])
        for skip in (1,2):
            keys.extend('skip'+str(skip)+':'+word for word in WORDS[2])
        vocabulary={key:j for j,key in enumerate(keys)}
    blocks=[]
    for start in range(0,len(records),2048):
        data=[];indices=[];indptr=[0]
        for r in records[start:start+2048]:
            row=descriptors(r)
            for key,value in row.items():
                j=vocabulary.get(key)
                if j is not None and value:
                    indices.append(j);data.append(value)
            indptr.append(len(data))
        blocks.append(sparse.csr_matrix((np.asarray(data,dtype=np.float64),indices,indptr),
                                        shape=(len(indptr)-1,len(vocabulary))))
    x=sparse.vstack(blocks,format='csr') if blocks else sparse.csr_matrix((0,len(vocabulary)))
    return x,vocabulary


def fit_sequence(records,y,weights,groups,context=None):
    keep=np.flatnonzero(weights>0)
    if len(keep)<10:return None
    rr=[records[i] for i in keep]
    x,vocabulary=design(rr)
    n_sequence=x.shape[1]
    context_means=context_scale=None
    if context is not None:
        numeric=np.asarray(context[keep],dtype=np.float64)
        finite=np.isfinite(numeric)
        context_means=np.sum(np.where(finite,numeric,0.),axis=0)/np.maximum(1,finite.sum(axis=0))
        numeric=np.where(finite,numeric,context_means)
        context_scale=np.maximum(np.std(numeric,axis=0),.03)
        x=sparse.hstack([x,sparse.csr_matrix(numeric)],format='csr')
    ids=np.empty(len(records),dtype=np.intp)
    for group,ix in enumerate(groups.values()):ids[ix]=group
    g=ids[keep]
    counts=np.bincount(g,minlength=len(groups))
    aggregate=sparse.csr_matrix((1/np.maximum(1,counts[g]),(g,np.arange(len(g)))),
                                shape=(len(groups),len(g)))
    means=(aggregate@x).toarray()
    # Centered variance, with a floor to avoid magnifying very rare motifs.
    variance=np.asarray(x.power(2).mean(axis=0)).ravel()-np.sum(counts[:,None]*means**2,axis=0)/len(g)
    scale=np.maximum(np.sqrt(np.maximum(variance,0)),.04)
    if context_scale is not None:
        # Retain the original physical-feature prior, while shrinking the much
        # larger sequence vocabulary more strongly than the physical terms.
        scale[:n_sequence]*=np.sqrt(.025/.015)
        scale[n_sequence:]=context_scale
    x=x.multiply(1/scale).tocsr()
    means/=scale
    root=np.sqrt(weights[keep])
    def mv(beta):return root*(x@beta-(means@beta)[g])
    def rmv(v):
        z=root*np.asarray(v).ravel()
        return np.asarray(x.T@z).ravel()-means.T@np.bincount(g,weights=z,minlength=len(groups))
    centered=LinearOperator(x.shape,matvec=mv,rmatvec=rmv,dtype=np.float64)
    alpha=max(100.,len(keep)*(.015 if context is not None else .025))
    coefficient=lsmr(centered,root*y[keep],damp=np.sqrt(alpha),atol=2e-5,btol=2e-5,maxiter=120)[0]/scale
    # Undo feature scaling here; inference is just rowwise dot products.
    return dict(vocabulary=vocabulary,coefficient=coefficient[:n_sequence],
                context_coefficient=coefficient[n_sequence:],context_means=context_means)


def predict_sequence(records,state,context=None):
    if not state:return np.zeros(len(records))
    x,_=design(records,state['vocabulary'])
    # CSR multiplication reduces each row in the same order in every batch.
    prediction=np.asarray(x@state['coefficient']).ravel()
    if context is not None and len(state.get('context_coefficient',[])):
        filled=np.where(np.isfinite(context),context,state['context_means'])
        prediction+=np.sum(filled*state['context_coefficient'],axis=1)
    return np.nan_to_num(prediction)
