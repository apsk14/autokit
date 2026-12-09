"""Control the variance of rare, longer recognition motifs separately."""
import sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from experiment import *
c=solver._contacts(x,solver._contact_groups(8));m,v=solver._motifs(x)
configs=[(1,1,1,1,1,1,2),(1,1,1,1,1,1,4),(1,1,1,1,1,2,4),(1,1,1,1,1,2,8),(1,1,1,1,2,4,8),(1,1,1,1,1,.5,2),(1,1,1,1,1,0,4)]
for weights in configs:
    w=np.repeat(weights,[len(a) for a in v]);a=sparse.hstack([c,m.multiply(w)],format='csr'); A=a[tr];B=a[va];At=A.T.tocsr()
    co=solver._ridge(A,At,target)
    print('LENGTH',weights,metric(B@co),flush=True)
