"""Development-only paired validation; not imported by the submitted solver.

Compare the working implementation with HEAD on identical held-out splits and
random generators. The solver itself reads neither files nor git history.
"""
import sys, pathlib, types, subprocess, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from experiment import *
import test_solver

if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_solver)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    baseline = types.ModuleType('baseline')
    exec(subprocess.check_output(['git', 'show', 'HEAD:solver.py'], text=True),
         baseline.__dict__)
    results = []
    for seed, ntrain in [(423, 9000), (17, 9000), (81, 9000),
                         (211, 9000), (701, 5800)]:
        order = np.random.default_rng(seed).permutation(len(y))
        train, valid = order[:ntrain], order[ntrain:]
        row = []
        for name, module in [('baseline', baseline), ('smoothed', solver)]:
            start = time.time()
            state = module.fit(x[train], y[train], np.random.default_rng(seed))
            pred = module.score(x[valid], state, np.random.default_rng(0))
            rho = float(spearmanr(pred, y[valid]).statistic)
            recall = len(set(np.argsort(pred)[-128:])
                         & set(np.argsort(y[valid])[-128:])) / 128
            elapsed = time.time() - start
            print('PAIRED', seed, ntrain, name, 'spearman', rho,
                  'recall', recall, 'seconds', elapsed, flush=True)
            row.append((rho, recall, elapsed))
        results.append(row)
    print('MEAN baseline/smoothed (spearman, recall, seconds)',
          np.mean(results, axis=0), flush=True)
