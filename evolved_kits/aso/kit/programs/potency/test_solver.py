"""Small contract and mechanistic regression tests; no held-out measurements."""
import unittest
from unittest.mock import patch
import numpy as np
import aso_features as F
from screen_ranking import ScreenCenteredSquaredError
from solver import fit_models, predict_matrix, training_targets, score


class MechanismTests(unittest.TestCase):
    def test_window_boundaries(self):
        aso = 'ACGUAC'
        site = F.A.revcomp(aso, rna=True)
        for left, right in [(150, 150), (17, 150), (150, 13)]:
            window = 'A' * left + site + 'C' * right
            pu = np.arange(len(window), dtype=float) / len(window)
            target = dict(substrate='pre_mRNA', binding_in_pre_mrna=(left, left + len(aso)))
            with patch.object(F.A, 'fold', return_value=dict(per_base_unpaired_prob=pu)):
                got = F.site_probabilities(aso, target, window)
            np.testing.assert_array_equal(got, pu[left:left + len(aso)])

    def test_unknown_coordinates(self):
        aso = 'ACGUAC'
        site = F.A.revcomp(aso, rna=True)
        window = 'A' * 17 + site + 'C' * 150
        pu = np.arange(len(window), dtype=float) / len(window)
        with patch.object(F.A, 'fold', return_value=dict(per_base_unpaired_prob=pu)):
            got = F.site_probabilities(aso, {}, window)
        np.testing.assert_array_equal(got, pu[17:23])

    def test_comparison_gradient(self):
        g = np.repeat(np.arange(3), [5, 7, 9])
        rng = np.random.default_rng(7)
        y = rng.normal(size=len(g))
        p = rng.normal(size=len(g))
        w = np.array([.5, 1., 2.])[g]
        loss = ScreenCenteredSquaredError(g)
        grad, _ = loss.gradient_hessian(y, p, w)
        shifted, _ = loss.gradient_hessian(y, p + np.array([3., -12., 100.])[g], w)
        np.testing.assert_allclose(grad, shifted, atol=1e-12)
        np.testing.assert_allclose(np.bincount(g, weights=grad), 0., atol=1e-12)


class RankingContractTests(unittest.TestCase):
    def test_rank_targets_ignore_screen_offsets(self):
        records = [dict(screen_id=str(i//8), y=float((i*3) % 8)) for i in range(24)]
        shifted = [dict(r, y=7*r['y'] + 100*int(r['screen_id'])) for r in records]
        y, w, _ = training_targets(records)
        yy, ww, _ = training_targets(shifted)
        np.testing.assert_array_equal(y, yy)
        np.testing.assert_array_equal(w, ww)
        _, flat, _ = training_targets([dict(screen_id='flat', y=9.) for _ in range(10)])
        np.testing.assert_array_equal(flat, 0.)

    def test_full_scorer_is_exactly_pointwise(self):
        rng = np.random.default_rng(23)
        x = rng.normal(size=(120, 6)).astype(np.float32)
        x[::9, 2] = np.nan
        records = [dict(screen_id=str(i//12), y=float(x[i,0]*2-x[i,1]**2)) for i in range(len(x))]
        state = fit_models(x, records, list('abcdef'), seed=3)
        def fake_matrix(rr, names=None):
            return x[[int(r['aso']) for r in rr]], list('abcdef')
        def run(indices):
            with patch('solver.matrix', side_effect=fake_matrix):
                return score([str(i) for i in indices], None, None, None, None, state, rng)
        full = run(range(len(x)))
        self.assertTrue(np.isfinite(full).all())
        for ix in ([2,6,99], [99], [99,6,2]):
            np.testing.assert_array_equal(run(ix), full[ix])
        self.assertEqual(score([],[],[],[],[],state,rng).shape, (0,))

    def test_missing_toolkit_preserves_context_schema(self):
        with patch.object(F, 'call', return_value=None):
            x, names = F.matrix([dict(aso='ACGU',target=None),dict(aso='',target={})])
        self.assertEqual(x.shape, (2,len(names)))
        self.assertIn('processing_acceptor_logdistance',names)
        self.assertIn('processing_intron_loglength',names)
        self.assertTrue(np.isnan(x[:,names.index('processing_intron_loglength')]).all())


if __name__ == '__main__':
    unittest.main()
