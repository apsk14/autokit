import sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from experiment import *
c=solver._contacts(x,solver._contact_groups(8));m,v=solver._motifs(x)
for seed in [17,81,211]:
    order=np.random.default_rng(seed).permutation(len(y)); train=order[:9000];valid=order[9000:]
    vv=y[train];rr=rankdata(vv);yt=.5*((vv-vv.mean())/vv.std()+(rr-rr.mean())/rr.std())
    for cs in [0.,.1,1.]:
        a=sparse.hstack([c*cs,m],format='csr');A=a[train];At=A.T.tocsr();B=a[valid]
        co=solver._ridge(A,At,yt)
        if cs==1:
            def objective(co):
                res=A@co-yt;ab=np.sqrt(co*co+1e-8)
                return float(.5*np.sum(res*res)+4.5*np.sum(co*co)+.3*ab.sum()),At@res+9*co+.3*co/ab
            co=solver._elastic(objective,co)
        p=B@co;k=128;rec=len(set(np.argsort(p)[-k:])&set(np.argsort(y[valid])[-k:]))/k
        print(seed,cs,float(spearmanr(p,y[valid]).statistic),rec,flush=True)
