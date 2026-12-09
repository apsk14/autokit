"""Regularized one-property response curves for molecular injury ranking.

Each learner is a single threshold on a named molecular descriptor. There are
no hidden multilayer/target-specific interactions: the result is an additive
sum of inspectable one-dimensional response curves. These are associations,
not causal dose-response functions. Fit state contains only learned thresholds
and coefficients; evaluation never re-estimates anything from the score batch.
"""
import numpy as np

PREFIXES = ('chem:', 'immune:', 'protein:', 'seq1:', 'seq2:',
            'cooperative:', 'paired:')


def fit_curves(x, y, names):
    """Greedy squared-error stumps with small steps and ridge-shrunk leaves.

    Exact observed-value splits avoid dependencies on private tree APIs. Leaf
    support grows with sample size, and an absolute floor prevents singleton
    response jumps. These row counts do not imply independent observations.
    """
    columns = np.array([i for i, name in enumerate(names)
                        if name.startswith(PREFIXES)], dtype=int)
    xx = np.asarray(x[:, columns], dtype=float)
    n, p = xx.shape
    base = float(np.mean(y))
    state = {'columns': columns, 'baseline': base, 'features': np.empty(0, dtype=int),
             'thresholds': np.empty(0), 'left': np.empty(0), 'right': np.empty(0)}
    min_leaf = max(10, int(.025*n))
    if n < 2*min_leaf or not p:
        return state
    order = np.argsort(xx, axis=0, kind='stable')
    sorted_x = np.take_along_axis(xx, order, axis=0)
    count = np.arange(1, n, dtype=float)[:, None]
    allowed = ((sorted_x[:-1] < sorted_x[1:]) &
               (count >= min_leaf) & (n-count >= min_leaf))
    if not allowed.any():
        return state
    residual = np.asarray(y, dtype=float)-base
    leaf_ridge = 10.
    learning_rate = .04
    features, thresholds, left, right = [], [], [], []
    for _ in range(120):
        total = residual.sum()
        sums = np.cumsum(residual[order], axis=0)[:-1]
        gains = sums*sums/(count+leaf_ridge)+(total-sums)**2/(n-count+leaf_ridge)
        gains[~allowed] = -np.inf
        row, col = np.unravel_index(np.argmax(gains), gains.shape)
        if gains[row, col] <= total*total/(n+leaf_ridge)+1e-12:
            break
        nl = row+1
        lval = learning_rate*sums[row, col]/(nl+leaf_ridge)
        rval = learning_rate*(total-sums[row, col])/(n-nl+leaf_ridge)
        threshold = sorted_x[row, col]/2+sorted_x[row+1, col]/2
        residual -= np.where(xx[:, col] <= threshold, lval, rval)
        features.append(int(col)); thresholds.append(float(threshold))
        left.append(float(lval)); right.append(float(rval))
    state.update(features=np.asarray(features,dtype=int),
                 thresholds=np.asarray(thresholds),
                 left=np.asarray(left), right=np.asarray(right))
    return state


def contributions(row, state):
    """Return a baseline and descriptor-local terms, with fixed fitted state."""
    values = np.asarray(row)[state['columns']]
    terms = np.where(values[state['features']] <= state['thresholds'],
                     state['left'], state['right'])
    return state['baseline'], state['columns'][state['features']], terms


def predict_row(row, state):
    baseline, _, terms = contributions(row, state)
    return float(baseline+terms.sum())
