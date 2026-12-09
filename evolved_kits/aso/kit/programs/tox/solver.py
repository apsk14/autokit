"""Chemistry-aware ASO injury ranking with auditable response curves.

A regularized regional recognition model is complemented by low-capacity,
one-property response curves. Both components decompose by molecular mechanism;
neither depends on target identity or on the other molecules being scored.
All measurement-derived quantities are learned only from fit() arguments.
"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from molecular_features import matrix
from additive_response import fit_curves, predict_row, contributions

_BASE = ('chem:', 'immune:', 'protein:', 'seq1:', 'seq2:')
_SURFACES = ('cluster:', 'sulfur_cluster:')
_COOPERATIVE = ('cooperative:',)
_CONTEXT = ('localpair:', 'paired:')
_VIEWS = ((('halves:',), .03, .5), (('halves:', 'position:'), .6, .5))


def fit(records, rng):
    valid = []
    labels = []
    for record in records:
        try:
            y = float(record.get('y', float('nan')))
            if np.isfinite(y):
                valid.append(record)
                labels.append(y)
        except (TypeError, ValueError, OverflowError):
            continue
    if not valid:
        return None
    x, all_names = matrix(valid)
    selected = [j for j, k in enumerate(all_names)
                if k.startswith(_BASE+_SURFACES+_COOPERATIVE+_CONTEXT+('halves:', 'position:'))]
    x = x[:, selected]
    names = tuple(all_names[j] for j in selected)
    y = np.asarray(labels, dtype=float)
    scale = StandardScaler().fit(x)
    # Extra context is only a correction: its standardized coefficients receive
    # 25 times the main-effect L2 penalty. Existing blocks retain their priors.
    amplitude = np.array([.3 if k.startswith(_SURFACES) else
                          .6 if k.startswith(_COOPERATIVE) else
                          .2 if k.startswith(_CONTEXT) else 1. for k in names])
    z = scale.transform(x)*amplitude
    coef = np.zeros(x.shape[1])
    views = []
    for extra, strength, weight in _VIEWS:
        keep = np.array([j for j, k in enumerate(names)
                         if k.startswith(_BASE+_SURFACES+_COOPERATIVE+_CONTEXT+extra)])
        main_count = sum(not names[j].startswith(_SURFACES+_COOPERATIVE+_CONTEXT) for j in keep)
        # Scarce rows per main descriptor call for a more conservative prior.
        # This smooth multiplier tends to 3 for sparse samples and 1 as evidence
        # accumulates; it depends on dimensions, never on a particular fit size.
        conservatism = 1.+2.*main_count/(len(valid)+main_count)
        alpha = max(1., len(valid)*strength*conservatism+.2*main_count)
        model = Ridge(alpha=alpha).fit(z[:, keep], y)
        c = np.zeros_like(coef)
        c[keep] = model.coef_*amplitude[keep]/scale.scale_[keep]
        coef += weight*c
        views.append(c)
    curves = fit_curves(x, y, names)
    main_count = sum(not name.startswith(_SURFACES+_COOPERATIVE+_CONTEXT)
                     for name in names)
    # One-dimensional curves are lower-capacity than the full positional model.
    # Let them contribute more when rows per linear descriptor are scarce. This
    # smooth complexity ratio is recomputed for every fit, never keyed to a size.
    curve_weight = .1+.4*main_count/(len(valid)+main_count)
    return {'names': names, 'coef': coef, 'mean': scale.mean_,
            'intercept': float(y.mean()), 'views': views,
            'curves': curves, 'curve_weight': float(curve_weight)}


def _record(aso, sugars, backbone, methyl):
    return {'aso': aso, 'sugars': sugars, 'backbone': backbone, 'm5c': methyl}


def _fallback(seq):
    """Sequence-only ordering if no measurements were supplied."""
    s = str(seq or '').upper()
    return float((s.count('G')-s.count('T'))/max(1, len(s)))


def score(asos, sugars, backbones, m5c, state, rng):
    out = np.zeros(len(asos), dtype=np.float64)
    for i, seq in enumerate(asos):
        try:
            out[i] = _fallback(seq)
            if state is None:
                continue
            row = _record(seq, sugars[i], backbones[i], m5c[i])
            x, _ = matrix([row], state['names'])
            value = float(state['intercept']+np.dot(x[0]-state['mean'], state['coef']))
            if state.get('curves') is not None:
                weight = state['curve_weight']
                value = (1-weight)*value+weight*predict_row(x[0], state['curves'])
            if np.isfinite(value):
                out[i] = value
        except Exception:
            # A malformed row must not abort scoring other molecules.
            pass
    return out


def explain(aso, sugars, backbone, m5c, state):
    """Linear and response-curve associations summing to score, NOT causality.

    In particular, an RNA fold is an imperfect proxy for a modified DNA gapmer,
    and correlated composition, motif and exposure terms can share credit.
    """
    if state is None:
        return {'unfitted_sequence_prior': _fallback(aso)}
    try:
        x, _ = matrix([_record(aso, sugars, backbone, m5c)], state['names'])
        terms = (x[0]-state['mean'])*state['coef']
        parts = {'baseline': state['intercept']}
        labels = {'chem': 'backbone_and_sugar', 'immune': 'immune_relevant_motifs',
                  'protein': 'PS_base_exposure', 'seq1': 'regional_base_composition',
                  'seq2': 'regional_dinucleotide_recognition', 'halves': 'regional_polarity',
                  'position': 'local_base_placement', 'cluster': 'base_patch_enrichment',
                  'sulfur_cluster': 'sulfur_patch_enrichment',
                  'cooperative': 'gap_wing_recognition_context',
                  'localpair': 'boundary_relative_dinucleotide_recognition',
                  'paired': 'fold_sequestered_base_correction'}
        for name, value in zip(state['names'], terms):
            block = name.split(':')[0]
            label = labels.get(block, block)
            if block in ('cluster', 'sulfur_cluster'):
                label += '_'+name.split(':')[1].split('_')[0]
            parts[label] = parts.get(label, 0.)+float(value)
        if state.get('curves') is not None:
            weight = state['curve_weight']
            parts = {key: (1-weight)*value for key, value in parts.items()}
            baseline, columns, values = contributions(x[0], state['curves'])
            parts['baseline'] += weight*baseline
            for column, value in zip(columns, values):
                block = state['names'][column].split(':')[0]
                label = 'response_curve_'+labels.get(block, block)
                parts[label] = parts.get(label, 0.)+weight*float(value)
        if not all(np.isfinite(v) for v in parts.values()):
            raise ValueError('nonfinite explanation')
        return parts
    except Exception:
        return {'unfitted_sequence_prior': _fallback(aso)}
