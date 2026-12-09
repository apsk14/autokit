import unittest
import numpy as np
from physical_response import fit_response, response_basis


class PhysicalResponseTests(unittest.TestCase):
    def setUp(self):
        self.names = ['thermo_dGint', 'site_pu_mean', 'gene', 'length']
        t = np.linspace(0., 1., 100)
        self.x = np.column_stack([-10.-20.*t, t, t*100., np.full(100, 20.)])
        self.x[::7, 1] = np.nan
        self.state = fit_response(self.x, self.names)

    def test_only_variable_physical_axes_are_expanded(self):
        self.assertEqual([j for j,_ in self.state], [0, 1])
        self.assertTrue(np.isnan(response_basis(self.x, self.state)[0]).any())

    def test_pointwise_permutations_and_missing(self):
        full = response_basis(self.x, self.state)
        for ix in ([2, 7, 99], [99], [99, 7, 2]):
            np.testing.assert_array_equal(response_basis(self.x[ix], self.state), full[ix])
        empty = response_basis(self.x[:0], self.state)
        self.assertEqual(empty.shape, (0, full.shape[1]))

    def test_saturates_outside_training_range(self):
        query = self.x[[1, 1, 1, 1]].copy()
        query[:, 0] = [-1e4, -1e3, 1e3, 1e4]
        expanded = response_basis(query, self.state)
        np.testing.assert_array_equal(expanded[0], expanded[1])
        np.testing.assert_array_equal(expanded[2], expanded[3])
        self.assertTrue(np.isfinite(expanded).all())

    def test_integrated_fit_and_score_are_pointwise(self):
        from unittest.mock import patch
        import solver
        records = [dict(aso=str(i), screen_id=str(i//10), y=float((i*7)%11))
                   for i in range(len(self.x))]
        def matrix(rr, names=None):
            return self.x[[int(r['aso']) for r in rr]].astype(np.float32), self.names
        rng = np.random.default_rng(14)
        with patch('solver.matrix', side_effect=matrix):
            state = solver.fit(records, rng)
            self.assertEqual(len(state['response']), 2)
            def predict(ix):
                return solver.score([str(i) for i in ix], None, None, None, None, state, rng)
            full = predict(range(len(records)))
            self.assertTrue(np.isfinite(full).all())
            # Numeric test ASOs have zero GC fallback scores. Ensure we really
            # exercised the fitted expanded model rather than its exception path.
            self.assertGreater(np.ptp(full), 1e-5)
            for ix in ([2,7,99], [99], [99,7,2]):
                np.testing.assert_array_equal(predict(ix), full[ix])

    def test_missing_and_small_training_sets(self):
        self.assertEqual(fit_response(np.full((100,4), np.nan), self.names), [])
        self.assertEqual(fit_response(self.x[:4], self.names), [])
        self.assertEqual(response_basis(self.x, []).shape, (100,0))


if __name__ == '__main__':
    unittest.main()
