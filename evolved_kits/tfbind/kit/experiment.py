"""Local held-out model comparisons; never imported by the submitted solver."""
import os,sys,pathlib,time
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=pathlib.Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'.dev_packages/numpy'),str(ROOT/'.dev_packages/scipy'),str(ROOT),os.environ['PYTHONPATH']]
import numpy as np
from scipy import sparse,linalg
from scipy.stats import rankdata,spearmanr
from scipy.sparse.linalg import cg,LinearOperator
from core import shape,thermo
import solver,itertools
z=np.load(os.environ['ASSAY_TRAIN']); x=z['class_x']; y=z['class_y']
rng=np.random.default_rng(423); perm=rng.permutation(len(y)); tr=perm[:9000]; va=perm[9000:]
raw=(y[tr]-y[tr].mean())/y[tr].std(); rank=rankdata(y[tr]); rank=(rank-rank.mean())/rank.std(); target=.5*(raw+rank)
def metric(p):
    k=128
    return round(float(spearmanr(p,y[va]).statistic),5),round(len(set(np.argsort(p)[-k:])&set(np.argsort(y[va])[-k:]))/k,4)
def fit_ridge(A,B,alpha=10):
    t=time.time(); At=A.T.tocsr() if sparse.issparse(A) else A.T
    diag=np.asarray(A.multiply(A).sum(axis=0)).ravel() if sparse.issparse(A) else np.sum(A*A,axis=0)
    op=LinearOperator((A.shape[1],)*2,matvec=lambda v:At@(A@v)+alpha*v)
    pre=LinearOperator(op.shape,matvec=lambda v:v/(diag+alpha))
    co,info=cg(op,At@target,M=pre,rtol=1e-5,maxiter=250)
    p=B@co
    return p,round(time.time()-t,2),info

def physical(x):
    a=shape.shape_matrix(x); b=thermo.thermo_matrix(x)
    return np.column_stack([a,b])

if __name__=='__main__':
    observed=set(map(tuple,x))
    print('strand pairs',sum(tuple(3-s[::-1]) in observed and tuple(3-s[::-1])!=tuple(s) for s in x),flush=True)
    st=time.time(); model=solver.fit(x[tr],y[tr],rng); p=solver.score(x[va],model,rng); print('BASE',metric(p),time.time()-st,flush=True)
    f=physical(x); r=physical(3-x[:,::-1]); print('physical features',f.shape,flush=True)
    # Orientation-invariant linear and quadratic geometry. Products before strand averaging.
    mean=f[tr].mean(0); scale=f[tr].std(0); scale[scale<1e-8]=1
    f=(f-mean)/scale; r=(r-mean)/scale
    for order in [1,2]:
        a=(f+r)/2
        if order==2:
            i,j=np.triu_indices(f.shape[1]); a=np.column_stack([a,(f[:,i]*f[:,j]+r[:,i]*r[:,j])/2])
        for alpha in [1,10,100,1000]:
            p,sec,info=fit_ridge(a[tr],a[va],alpha); print('PHYS',order,alpha,metric(p),sec,info,flush=True)
    for degree in [2,3,4]:
        groups=[(pos,1.) for order in range(1,degree+1) for pos in itertools.combinations(range(8),order)]
        a=solver._contacts(x,groups)
        for alpha in [1,10,100]:
            p,sec,info=fit_ridge(a[tr],a[va],alpha); print('CONTACT',degree,alpha,metric(p),sec,info,flush=True)
