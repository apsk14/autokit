"""Paired end-to-end validation against the unmodified parent implementation."""
import sys,pathlib,types,subprocess,unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from experiment import *
import test_solver
suite=unittest.defaultTestLoader.loadTestsFromModule(test_solver)
if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
    raise SystemExit(1)
parent=types.ModuleType('parent_solver')
exec(compile(subprocess.check_output(['git','show','HEAD:solver.py'],text=True),'<parent_solver>','exec'),parent.__dict__)
results=[]
for seed,ntrain in [(423,9000),(17,9000),(81,9000),(701,5800),(867,11000)]:
    order=np.random.default_rng(seed).permutation(len(y));train=order[:ntrain];valid=order[ntrain:]
    row=[]
    for name,module in [('parent',parent),('spaced',solver)]:
        start=time.time();state=module.fit(x[train],y[train],np.random.default_rng(seed))
        p=module.score(x[valid],state,np.random.default_rng(seed));seconds=time.time()-start
        rho=float(spearmanr(p,y[valid]).statistic);k=128;top=np.argsort(p)[-k:]
        recall=len(set(top)&set(np.argsort(y[valid])[-k:]))/k
        row.append((rho,recall))
        print('FINAL',seed,ntrain,name,'rho',rho,'recall',recall,'seconds',seconds,flush=True)
    results.append(row)
means=np.mean(np.asarray(results),axis=0)
print('MEAN parent/spaced [rho, recall]',means,flush=True)
