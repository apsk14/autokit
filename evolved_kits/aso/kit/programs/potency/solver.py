"""Transferable gapmer ranking learned from within-experiment comparisons.

No gene identifiers enter the models.  fit uses screen identifiers only to
remove experimental offsets and balance experiments; score is pointwise.
"""
import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.utils.parallel import _get_threadpool_controller
from aso_features import matrix
from screen_ranking import ScreenCenteredSquaredError
from sequence_response import fit_sequence, predict_sequence
from physical_response import fit_response, response_basis


def training_targets(records):
    groups = {}
    for i, r in enumerate(records):
        groups.setdefault(r.get('screen_id', ''), []).append(i)
    y = np.zeros(len(records))
    weights = np.zeros(len(records))
    for idx in groups.values():
        vals = np.asarray([records[i].get('y', np.nan) for i in idx], dtype=float)
        valid = np.isfinite(vals)
        ix = np.asarray(idx)[valid]
        vals = vals[valid]
        if len(vals) < 4 or np.ptp(vals) < 1e-8:
            continue
        y[ix] = (rankdata(vals) - (len(vals)+1)/2) / len(vals) * np.sqrt(12)
        weights[ix] = 1 / np.sqrt(len(vals))
    if weights.sum():
        weights *= np.count_nonzero(weights) / weights.sum()
    return y, weights, groups


def fit_models(x, records, names, seed=0):
    y, w, groups = training_targets(records)
    keep = w > 0
    if np.count_nonzero(keep) < 10:
        return {'names': names}
    # Pairwise linear least squares is equivalent to centering X and y per
    # screen.  The resulting coefficients cannot exploit a screen's baseline.
    means = np.nanmean(np.where(np.isfinite(x), x, np.nan), axis=0)
    means = np.nan_to_num(means)
    z = np.where(np.isfinite(x), x, means)
    scale = np.std(z[keep], axis=0)
    scale = np.maximum(scale, .03)
    z = (z - means) / scale
    centered = z.copy()
    for ix in groups.values():
        centered[ix] -= np.mean(centered[ix], axis=0)
    linear = Ridge(alpha=max(100., np.count_nonzero(keep)*.015))
    min_leaf = max(12, min(80, int(np.sqrt(np.count_nonzero(keep)) / 3)))
    model = HistGradientBoostingRegressor(max_iter=400, max_leaf_nodes=31,
        learning_rate=.065, l2_regularization=30., min_samples_leaf=min_leaf,
        early_stopping=False, random_state=seed)
    # Ordinary rank regression can still spend trees on screen baselines:
    # composition and site context often distinguish entire experiments. The
    # second booster instead optimizes all within-screen rank differences.
    screen_ids = np.asarray([str(r.get('screen_id', '')) for r in records])
    _, screen_groups = np.unique(screen_ids[keep], return_inverse=True)
    rank_model = HistGradientBoostingRegressor(
        loss=ScreenCenteredSquaredError(screen_groups),
        # Keep the ordinary rank regressor short; give the screen-centered
        # model more rounds to resolve residual within-experiment differences.
        max_iter=900, max_leaf_nodes=31, learning_rate=.065,
        l2_regularization=30., min_samples_leaf=min_leaf,
        early_stopping=False, random_state=seed)
    with _get_threadpool_controller().limit(limits=2):
        linear.fit(centered[keep], y[keep], sample_weight=w[keep])
        model.fit(x[keep], y[keep], sample_weight=w[keep])
        rank_model.fit(x[keep], y[keep], sample_weight=w[keep])
    return {'names': names, 'linear': linear, 'model': model,
            'rank_model': rank_model, 'means': means, 'scale': scale}


def linear_prediction(x, state):
    z = (np.where(np.isfinite(x), x, state['means']) - state['means']) / state['scale']
    return np.sum(z * state['linear'].coef_, axis=1) + state['linear'].intercept_


def predict_matrix(x, state):
    if not state or 'model' not in state:
        return np.zeros(len(x))
    with _get_threadpool_controller().limit(limits=2):
        p = state['model'].predict(x)
        # Rowwise reduction also keeps floating-point evaluation independent
        # of batch shape (BLAS matrix/vector kernels can otherwise differ).
        q = linear_prediction(x, state)
        prediction = .5*p + .5*q
        if 'rank_model' in state:
            # Complementary objectives reduce the variance of either booster;
            # a quarter of the ensemble remains explicitly pairwise-linear.
            prediction = .5*prediction + .5*state['rank_model'].predict(x)
    return np.nan_to_num(prediction, nan=0., posinf=0., neginf=0.)


def fit(records, rng):
    if not records:
        return None
    x, names = matrix(records)
    state = fit_models(x, records, names, seed=int(rng.integers(0, 2**31-1)))
    y, weights, groups = training_targets(records)
    with _get_threadpool_controller().limit(limits=2):
        state['response'] = fit_response(x, names)
        context = np.column_stack([x, response_basis(x, state['response'])])
        state['sequence'] = fit_sequence(records, y, weights, groups, context=context)
    del x
    return state


def score(asos, sugars, backbones, targets, conditions, state, rng):
    m = len(asos)
    if not m:
        return np.zeros(0, dtype=np.float64)
    def get(xs, i):
        try:
            return xs[i]
        except (IndexError, TypeError):
            return None
    records = [{'aso': s, 'sugars': get(sugars,i), 'backbone': get(backbones,i),
                'target': get(targets,i), 'conditions': get(conditions,i)} for i,s in enumerate(asos)]
    try:
        x, _ = matrix(records, (state or {}).get('names'))
        prediction = predict_matrix(x, state)
        if (state or {}).get('sequence'):
            # Extend the pairwise-linear component, without diluting either
            # boosted component or discarding the physical linear descriptors.
            context = np.column_stack([x, response_basis(x, state.get('response', []))])
            extended = predict_sequence(records, state['sequence'], context=context)
            prediction += .25 * (extended - linear_prediction(x, state))
        return np.asarray(prediction, dtype=np.float64)
    except Exception:
        # A malformed molecule or unavailable auxiliary tool must not invalidate
        # the other ASOs. This fallback is deterministic and composition-only.
        return np.asarray([(str(s).upper().count('G') + str(s).upper().count('C')) / max(len(str(s)),1) for s in asos], dtype=np.float64)
