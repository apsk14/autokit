"""Smooth register-dependent affinities for a motif rather than one weight per site."""
import sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from experiment import *

def register(s,vocab,degree=2):
    s=np.asarray(s,dtype=np.int32);rc=3-s[:,::-1];blocks=[]
    for order in range(2,7):
        vocabulary=vocab[order-1];codes=np.concatenate([solver._word_codes(s,order),solver._word_codes(rc,order)],axis=1)
        columns=np.searchsorted(vocabulary,codes);valid=columns<len(vocabulary)
        valid &= vocabulary[np.minimum(columns,len(vocabulary)-1)]==codes
        rows=np.broadcast_to(np.arange(len(s))[:,None],codes.shape)
        u=np.linspace(-1,1,9-order)
        for power in range(1,degree+1):
            w=u**power
            if power==2:w-=w.mean()
            data=np.broadcast_to(np.tile(w,2)*.25,codes.shape)
            blocks.append(sparse.csr_matrix((data[valid],(rows[valid],columns[valid])),shape=(len(s),len(vocabulary))))
    return sparse.hstack(blocks,format='csr')
if __name__=='__main__':
    c=solver._contacts(x,solver._contact_groups(8));m,v=solver._motifs(x);g=register(x,v)
    for scale in [.25,.5,1,2]:
        a=sparse.hstack([c,m,g*scale],format='csr');A=a[tr];At=A.T.tocsr();B=a[va]
        for rawweight in [.5,0.,1.]:
            target=rawweight*raw+(1-rawweight)*rank
            co=solver._ridge(A,At,target)
            print('REGISTER',scale,rawweight,metric(B@co),flush=True)
