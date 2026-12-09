"""Nonlinear, strand-symmetric histogram boosting prototype."""
import sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from experiment import *

def features(s):
    return np.column_stack([physical(s),np.concatenate([(s==b).astype(float) for b in range(4)],axis=1)])

def grow(bins,codes,residual,depth,nbins=32,l2=20,minleaf=35):
    n,p=bins.shape
    def node(rows,d):
        if d==0 or len(rows)<2*minleaf:
            return float(residual[rows].sum()/(len(rows)+l2))
        ix=codes[rows].ravel()
        counts=np.bincount(ix,minlength=p*nbins).reshape(p,nbins).cumsum(1)
        sums=np.bincount(ix,weights=np.repeat(residual[rows],p),minlength=p*nbins).reshape(p,nbins).cumsum(1)
        total=sums[:,-1:]; right=len(rows)-counts
        gains=sums*sums/(counts+l2)+(total-sums)**2/(right+l2)
        gains[(counts<minleaf)|(right<minleaf)]=-np.inf
        f,t=np.unravel_index(np.argmax(gains),gains.shape)
        if not np.isfinite(gains[f,t]):return float(residual[rows].sum()/(len(rows)+l2))
        mask=bins[rows,f]<=t
        return (int(f),int(t),node(rows[mask],d-1),node(rows[~mask],d-1))
    return node(np.arange(n),depth)

def predict(tree,bins):
    out=np.empty(len(bins))
    def rec(t,rows):
        if isinstance(t,float):out[rows]=t;return
        f,v,l,r=t; mask=bins[rows,f]<=v
        rec(l,rows[mask]);rec(r,rows[~mask])
    rec(tree,np.arange(len(bins)))
    return out

if __name__=='__main__':
    F=np.concatenate([features(x),features(3-x[:,::-1])]); n=len(x)
    train=np.concatenate([tr,tr+n]); valid=np.concatenate([va,va+n])
    cuts=[np.unique(np.quantile(F[train,j],np.arange(1,32)/32)) for j in range(F.shape[1])]
    bins=np.stack([np.searchsorted(cuts[j],F[:,j]) for j in range(F.shape[1])],axis=1).astype(np.int32)
    bt=bins[train]; bv=bins[valid];codes=bt+32*np.arange(bt.shape[1])
    for depth in [2,3,4]:
        pred=np.zeros(len(train)); pv=np.zeros(len(valid));yt=np.tile(target,2);t=time.time()
        for k in range(600):
            tree=grow(bt,codes,yt-pred,depth)
            pred+=.05*predict(tree,bt);pv+=.05*predict(tree,bv)
            if (k+1) in [100,200,400,600]:
                pp=(pv[:len(va)]+pv[len(va):])/2
                print('BOOST',depth,k+1,metric(pp),round(time.time()-t,2),flush=True)
