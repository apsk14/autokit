"""Development validation. No data is read by the actual solver."""
import sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from experiment import *
import unittest,test_solver
suite=unittest.defaultTestLoader.loadTestsFromModule(test_solver)
result=unittest.TextTestRunner(verbosity=2).run(suite)
if not result.wasSuccessful():raise SystemExit(1)
for seed,ntrain in [(423,9000),(17,9000),(81,9000),(211,9000),(701,5800)]:
    order=np.random.default_rng(seed).permutation(len(y));train=order[:ntrain];valid=order[ntrain:]
    t=time.time();state=solver.fit(x[train],y[train],np.random.default_rng(seed));pred=solver.score(x[valid],state,np.random.default_rng(seed))
    seconds=time.time()-t
    # Paired ablation: identical contacts and vocabulary, without the contrast.
    A,_=solver._design(x[train],state[0],state[1])
    B,_=solver._design(x[valid],state[0],state[1])
    baseline=B@solver._ridge(A,A.T.tocsr(),solver._target(y[train]))
    k=128; recall=len(set(np.argsort(pred)[-k:])&set(np.argsort(y[valid])[-k:]))/k
    base_recall=len(set(np.argsort(baseline)[-k:])&set(np.argsort(y[valid])[-k:]))/k
    rho=spearmanr(pred,y[valid]).statistic;base_rho=spearmanr(baseline,y[valid]).statistic
    print('FINAL',seed,'ntrain',ntrain,'strength',state[0][0][1],
          'baseline',base_rho,'spearman',rho,'delta',rho-base_rho,
          'base_recall',base_recall,'recall',recall,'seconds',seconds,flush=True)
