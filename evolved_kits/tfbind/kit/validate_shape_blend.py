"""Paired validation of the actual solver against its unchanged parent.

Development only: never imported by solver.py. Measurements are loaded by the
existing experiment harness. No fitted parameters are written to disk.
"""
import sys
import pathlib
import subprocess
import types
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from experiment import *

parent = types.ModuleType('parent_solver')
exec(compile(subprocess.check_output(['git', 'show', 'HEAD:solver.py'], text=True),
             '<parent_solver>', 'exec'), parent.__dict__)
results = []
for seed, ntrain in [(423, 9000), (17, 9000), (81, 9000), (701, 5800), (867, 11000)]:
    order = np.random.default_rng(seed).permutation(len(y))
    train, valid = order[:ntrain], order[ntrain:]
    row = []
    for name, module in [('parent', parent), ('geometry', solver)]:
        start = time.time()
        state = module.fit(x[train], y[train], np.random.default_rng(seed))
        prediction = module.score(x[valid], state, np.random.default_rng(seed))
        rho = float(spearmanr(prediction, y[valid]).statistic)
        top = np.argsort(prediction)[-128:]
        recall = len(set(top) & set(np.argsort(y[valid])[-128:])) / 128
        row.append([rho, recall])
        print('PAIRED', seed, ntrain, name, rho, recall,
              'seconds', round(time.time() - start, 2), flush=True)
    results.append(row)
print('MEAN parent/geometry [Spearman, recall@128]', np.mean(results, axis=0), flush=True)
