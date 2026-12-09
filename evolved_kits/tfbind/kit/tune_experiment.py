"""Tune motif selection without changing the validation split."""
import sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from experiment import *
c=solver._contacts(x,solver._contact_groups(8)); m,vocab=solver._motifs(x)
for scale in [.5,1.,2.,4.]:
    a=sparse.hstack([c,m*scale],format='csr'); A=a[tr]; B=a[va]; At=A.T.tocsr()
    initial=solver._ridge(A,At,target)
    print('RIDGE',scale,metric(B@initial),flush=True)
    for l1 in [.3,1.,3.,10.]:
        def objective(coef):
            res=A@coef-target; ab=np.sqrt(coef*coef+1e-8)
            return float(.5*np.sum(res*res)+4.5*np.sum(coef*coef)+l1*ab.sum()),At@res+9*coef+l1*coef/ab
        st=time.time(); co=solver._elastic(objective,initial)
        print('SELECT',scale,l1,metric(B@co),time.time()-st,flush=True)
