"""Tune the relative priors on positional and moving contacts."""
import sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from experiment import *
c=solver._contacts(x,solver._contact_groups(8));m,v=solver._motifs(x)
for cs in [.1,.3,1,3]:
    a=sparse.hstack([c*cs,m],format='csr')
    for alpha in [1,3,9,30]:
        p,sec,info=fit_ridge(a[tr],a[va],alpha)
        print('PRIOR',cs,alpha,metric(p),sec,flush=True)
