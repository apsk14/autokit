"""Compare directional contacts, local words and latent target transforms."""
import sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from experiment import *
from scipy.special import ndtri

def contacts(x,degree,symmetric):
    if symmetric:
        return solver._contacts(x,[(p,1.) for d in range(1,degree+1) for p in itertools.combinations(range(8),d)])
    ix=[]; offset=0
    for d in range(1,degree+1):
        for p in itertools.combinations(range(8),d):
            ix.append(offset+x[:,p]@(4**np.arange(d))); offset+=4**d
    ix=np.stack(ix,axis=1)
    return sparse.csr_matrix((np.ones(ix.size),ix.ravel(),np.arange(len(x)+1)*ix.shape[1]),shape=(len(x),offset))

targets={'blend':target,'raw':raw,'rank':rank,'normal':ndtri((rankdata(y[tr])-.5)/len(tr)), 'upper_log':-np.log(np.maximum(y[tr].max()*1.01-y[tr],1e-5))}
for k,v in targets.items():targets[k]=(v-v.mean())/v.std()
for symmetric in [False,True]:
    for degree in [2,3,4]:
        a=contacts(x,degree,symmetric)
        for alpha in [1,10,100]:
            for transform in ['blend','normal']:
                target=targets[transform]
                fit_ridge.__globals__['target']=target
                p,sec,info=fit_ridge(a[tr],a[va],alpha)
                print('FEATURE',symmetric,degree,alpha,transform,metric(p),sec,flush=True)
# Contiguous words in their measured register.
blocks=[]
for d in range(1,8):
    groups=[(tuple(range(i,i+d)),1.) for i in range(9-d)]
    block=solver._contacts(x,groups); blocks.append(block)
    if d>=3:
        a=sparse.hstack(blocks,format='csr')
        for alpha in [.1,1,10]:
            target=targets['blend'];fit_ridge.__globals__['target']=target
            p,sec,info=fit_ridge(a[tr],a[va],alpha)
            print('LOCAL',d,alpha,metric(p),sec,flush=True)
