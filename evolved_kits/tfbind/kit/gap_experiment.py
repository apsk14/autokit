"""Spaced motifs share contact geometry across all possible registers."""
import sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from experiment import *

def gapped(s):
    s=np.asarray(s,dtype=np.int32); rc=3-s[:,::-1];blocks=[]
    for width in range(3,8):
        for order in range(2,min(4,width-1)+1):
            for mid in itertools.combinations(range(1,width-1),order-2):
                pattern=np.array((0,)+mid+(width-1,))
                mirror=tuple(width-1-pattern[::-1])
                if tuple(pattern)>mirror:continue
                codes=np.concatenate([a[:,pattern+i]@(4**np.arange(order)) for a in [s,rc] for i in range(9-width)],axis=0)
                rows=np.tile(np.arange(len(s)),2*(9-width))
                blocks.append(sparse.csr_matrix((np.full(len(rows),.25),(rows,codes)),shape=(len(s),4**order)))
    return sparse.hstack(blocks,format='csr')
if __name__=='__main__':
    c=solver._contacts(x,solver._contact_groups(8));m,v=solver._motifs(x);g=gapped(x)
    print('GAP SHAPE',g.shape,flush=True)
    for ms in [1,2]:
        for gs in [.25,.5,1,2]:
            a=sparse.hstack([c,m*ms,g*gs],format='csr')
            p,sec,info=fit_ridge(a[tr],a[va],9)
            print('GAP',ms,gs,metric(p),sec,flush=True)
