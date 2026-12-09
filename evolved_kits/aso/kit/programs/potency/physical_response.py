"""Smooth, saturating response curves for molecule and substrate physics.

Affinity and opening costs are not linear efficacy scales: once binding is
saturated, stronger binding need not improve cleavage. Low-dimensional splines
let those responses be learned without a tree's gene-specific conjunctions.
Knots are learned in fit, and prediction never uses the queried batch's range.
"""
import numpy as np
from sklearn.preprocessing import SplineTransformer

# These are physical axes, not gene, transcript, assay or position identifiers.
RESPONSE_AXES = (
    'thermo_dGint', 'thermo_aso_mfe', 'thermo_aso_paired_frac',
    'oligo_dg_bimolecular', 'oligo_dg_unimolecular',
    'site_pu_mean', 'dna_pu_mean', 'site_opening', 'dna_opening',
    'rnaup_dGu_l', 'rnaup_dGu_s', 'effective_binding_up',
    'intarna_dg_opening_target', 'intarna_dg_opening_query',
    'effective_binding_intarna', 'enzyme_gap_mean', 'enzyme_gap_best',
    'gc', 'gap_length', 'length',
)


def fit_response(context, names):
    """Fit each univariate basis on finite training values only."""
    state = []
    for name in RESPONSE_AXES:
        if name not in names:
            continue
        j = names.index(name)
        values = np.asarray(context[:, j], dtype=float)
        values = values[np.isfinite(values)]
        if len(values) < 20:
            continue
        knots = np.unique(np.quantile(values, [.05, .275, .5, .725, .95]))
        if len(knots) < 3:
            continue
        transformer = SplineTransformer(knots=knots[:, None], degree=2,
                                        include_bias=False, extrapolation='constant')
        transformer.fit(values[:, None])
        state.append((j, transformer))
    return state


def response_basis(context, state):
    """Missing physics stays missing; bounds and knots are training-fixed."""
    pieces = []
    for j, transformer in state:
        values = np.asarray(context[:, j], dtype=float)
        missing = ~np.isfinite(values)
        # The placeholder is discarded below; fixed extrapolation makes any
        # finite value safe without inspecting the transformer's spline internals.
        safe = np.where(missing, 0., values)
        # Empty score batches are supported without calling sklearn.transform.
        if len(safe):
            basis = transformer.transform(safe[:, None])
            basis[missing] = np.nan
        else:
            basis = np.empty((0, transformer.n_features_out_))
        pieces.append(basis)
    return np.column_stack(pieces) if pieces else np.empty((len(context), 0))
