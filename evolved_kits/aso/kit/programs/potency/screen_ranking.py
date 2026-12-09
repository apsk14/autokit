"""Within-screen boosting: learn comparisons, not experiment baselines."""
import numpy as np
from sklearn._loss.loss import HalfSquaredError


class ScreenCenteredSquaredError(HalfSquaredError):
    """Squared error on all within-screen pairwise rank differences.

    Centering residuals is equivalent to using all pairs in each screen, but
    takes linear rather than quadratic time. A screen-constant covariate has
    zero gradient and cannot be used to memorize its knockdown baseline.
    """
    def __init__(self, groups):
        super().__init__(sample_weight=np.ones(1))
        self.groups = np.asarray(groups, dtype=np.intp)
        self.counts = np.bincount(self.groups)
        self.constant_hessian = False

    def gradient_hessian(self, y_true, raw_prediction, sample_weight=None,
                         gradient_out=None, hessian_out=None, n_threads=1):
        residual = np.asarray(raw_prediction).reshape(-1) - y_true
        means = np.bincount(self.groups, weights=residual) / np.maximum(self.counts, 1)
        gradient = residual - means[self.groups]
        if sample_weight is not None:
            gradient *= sample_weight
        if gradient_out is None:
            gradient_out = gradient
        else:
            gradient_out[...] = gradient.reshape(gradient_out.shape)
        # An upper bound on the diagonal Hessian is stable for small screens
        # and avoids the dense off-diagonal blocks of the exact pairwise loss.
        hessian = np.ones_like(gradient) if sample_weight is None else sample_weight
        if hessian_out is None:
            hessian_out = hessian.copy()
        else:
            hessian_out[...] = hessian.reshape(hessian_out.shape)
        return gradient_out, hessian_out
