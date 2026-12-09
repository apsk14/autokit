"""Development-only paired validation of class-balanced controls.

The baseline is loaded from git, not shipped model data. The actual solver never
reads a file or imports this development script.
"""
import sys,pathlib,types,subprocess
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from experiment import *
import unittest,test_solver

if __name__ == '__main__':
    old=types.ModuleType('baseline')
    exec(subprocess.check_output(['git','show','HEAD:solver.py'],text=True),old.__dict__)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_solver))
    if not result.wasSuccessful():raise SystemExit(1)
    rows=[]
    for seed,ntrain in [(423,9000),(17,9000),(81,9000),(211,9000),(701,5800)]:
        ix=np.random.default_rng(seed).permutation(len(x));train=ix[:ntrain];valid=ix[ntrain:]
        row=[]
        for name,module in [('baseline',old),('balanced',solver)]:
            t=time.time();state=module.fit(x[train],y[train],np.random.default_rng(seed))
            p=module.score(x[valid],state,None);seconds=time.time()-t
            rho=float(spearmanr(p,y[valid]).statistic)
            recall=len(set(np.argsort(p)[-128:])&set(np.argsort(y[valid])[-128:]))/128
            print('PAIRED',seed,ntrain,name,'spearman',rho,'recall',recall,'seconds',seconds,flush=True)
            row.append((rho,recall,seconds))
        rows.append(row)
    print('MEAN baseline/balanced (spearman, recall, seconds)',np.mean(rows,axis=0),flush=True)
