"""Held-out nonlinear geometry comparison."""
import sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from experiment import *
from scipy.spatial.distance import cdist
# Use 4500 training cases for a quick kernel comparison.
tr=tr[:4500]
raw=(y[tr]-y[tr].mean())/y[tr].std(); rank=rankdata(y[tr]); rank=(rank-rank.mean())/rank.std(); target=.5*(raw+rank)
f=physical(x); r=physical(3-x[:,::-1])
# Symmetric strand representation via the two-orientation kernel mean embedding.
mean=np.concatenate([f[tr],r[tr]]).mean(0); scale=np.concatenate([f[tr],r[tr]]).std(0); scale[scale<1e-8]=1
f=(f-mean)/scale; r=(r-mean)/scale
D=cdist(f[tr],f[tr],'sqeuclidean'); E=cdist(f[tr],r[tr],'sqeuclidean')
d=cdist(f[va],f[tr],'sqeuclidean'); e=cdist(f[va],r[tr],'sqeuclidean')
for width in [10,30,100,300]:
    K=(np.exp(-D/width)+np.exp(-E/width))/2
    V=(np.exp(-d/width)+np.exp(-e/width))/2
    for alpha in [.001,.01,.1,1]:
        a=K.copy(); a.flat[::len(tr)+1]+=alpha
        co=linalg.solve(a,target,assume_a='pos',check_finite=False)
        print('GEOMETRY KERNEL',width,alpha,metric(V@co),flush=True)
# A tensor product mismatch kernel fits higher-order base contacts implicitly.
H=np.zeros((len(tr),len(tr))); J=H.copy(); h=np.zeros((len(va),len(tr))); j=h.copy()
for i in range(8):
    H+=x[tr,i,None]!=x[tr,i]; J+=x[tr,i,None]!=(3-x[tr,7-i])
    h+=x[va,i,None]!=x[tr,i]; j+=x[va,i,None]!=(3-x[tr,7-i])
for width in [1,2,4,8]:
    K=(np.exp(-H/width)+np.exp(-J/width))/2
    V=(np.exp(-h/width)+np.exp(-j/width))/2
    for alpha in [.001,.01,.1,1]:
        a=K.copy(); a.flat[::len(tr)+1]+=alpha
        co=linalg.solve(a,target,assume_a='pos',check_finite=False)
        print('MISMATCH KERNEL',width,alpha,metric(V@co),flush=True)
