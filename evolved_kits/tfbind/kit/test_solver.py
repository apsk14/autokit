"""Contract and generalization checks on synthetic measurements."""
import unittest
import numpy as np
from scipy.stats import spearmanr
import solver


class BindingModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(701)
        cls.x = rng.integers(0, 4, size=(1200, 8), dtype=np.uint8)
        # Synthetic strand-invariant positional and cooperative binding energy.
        def energy(x):
            return (1.3 * (x[:, 2] == 2) - 0.7 * (x[:, 5] == 1)
                    + 0.8 * ((x[:, 1] == 0) & (x[:, 4] == 3)))
        cls.y = (energy(cls.x) + energy(3 - cls.x[:, ::-1])) / 2
        cls.state = solver.fit(cls.x[:950], cls.y[:950], rng)

    def test_generalizes_to_unseen_sequences(self):
        pred = solver.score(self.x[950:], self.state, np.random.default_rng(1))
        self.assertGreater(spearmanr(pred, self.y[950:]).statistic, 0.90)
        self.assertEqual(pred.dtype, np.float64)
        self.assertTrue(np.all(np.isfinite(pred)))

    def test_batch_and_order_independence(self):
        x = self.x[950:970]
        rng = np.random.default_rng(2)
        batch = solver.score(x, self.state, rng)
        separate = np.concatenate([solver.score(a[None], self.state, rng) for a in x])
        np.testing.assert_allclose(batch, separate, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(batch[::-1], solver.score(x[::-1], self.state, rng),
                                   atol=1e-12, rtol=1e-12)
        self.assertEqual(solver.score(x[:0], self.state, rng).shape, (0,))

    def test_reverse_complement_symmetry(self):
        rng = np.random.default_rng(3)
        x = self.x[950:]
        np.testing.assert_allclose(solver.score(x, self.state, rng),
                                   solver.score(3 - x[:, ::-1], self.state, rng),
                                   atol=1e-12, rtol=1e-12)

    def test_fit_is_reproducible(self):
        state = solver.fit(self.x[:950], self.y[:950], np.random.default_rng(701))
        rng = np.random.default_rng(4)
        np.testing.assert_allclose(solver.score(self.x[950:], state, rng),
                                   solver.score(self.x[950:], self.state, rng),
                                   atol=1e-12, rtol=1e-12)

    def test_constant_measurements_are_safe(self):
        rng = np.random.default_rng(5)
        state = solver.fit(self.x[:20], np.ones(20), rng)
        np.testing.assert_array_equal(solver.score(self.x[950:], state, rng),
                                      np.zeros(250))


class BackgroundContrastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(817)
        cls.x = rng.integers(0, 4, size=(2100, 8), dtype=np.uint8)
        rc = 3 - cls.x[:, ::-1]
        def energy(s):
            return ((s[:, 2] == 0).astype(float)
                    + 0.8 * ((s[:, 1] == 1) & (s[:, 3] == 2)))
        cls.y = (energy(cls.x) + energy(rc)) / 2
        cls.state = solver.fit(cls.x[:2000], cls.y[:2000],
                               np.random.default_rng(99))

    def test_controls_preserve_strand_balanced_base_marginals(self):
        x = self.x[:100]
        controls = solver._shuffle_controls(x, np.random.default_rng(12), copies=2)
        pool = np.concatenate([x, 3 - x[:, ::-1]])
        self.assertEqual(controls.shape, (400, 8))
        for i in range(8):
            np.testing.assert_array_equal(np.sort(controls[:, i]),
                                          np.sort(np.tile(pool[:, i], 2)))

    def test_background_loss_is_invariant_to_duplicating_controls(self):
        groups = solver._contact_groups(8, 0.1)
        measured = self.x[:120]
        controls = self.x[120:200]
        calibration = self.x[200:240]
        _, vocabularies = solver._motifs(np.concatenate([measured, controls]))
        design, _ = solver._design(measured, groups, vocabularies)
        first = solver._background_contrast(design, controls, calibration,
                                            groups, vocabularies)
        repeated = solver._background_contrast(
            design, np.tile(controls, (3, 1)), calibration, groups, vocabularies)
        # The ridge CG solve stops at a relative residual of about 1e-6.
        np.testing.assert_allclose(first, repeated, atol=3e-6, rtol=3e-6)
        self.assertGreater(np.linalg.norm(first), 0)

    def test_corrected_scores_obey_contract(self):
        # Ensure these checks exercise the geometry-enabled public scorer too.
        self.assertIsNotNone(self.state[3])
        x = self.x[2000:2012]
        rng = np.random.default_rng(13)
        batch = solver.score(x, self.state, rng)
        singleton = np.array([solver.score(s[None], self.state, rng)[0] for s in x])
        np.testing.assert_allclose(batch, singleton, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(batch, solver.score(3 - x[:, ::-1], self.state, rng),
                                   atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(batch[::-1], solver.score(x[::-1], self.state, rng),
                                   atol=1e-12, rtol=1e-12)
        self.assertTrue(np.all(np.isfinite(batch)))
        self.assertEqual(batch.dtype, np.float64)
        self.assertEqual(solver.score(x[:0], self.state, rng).shape, (0,))
        pred = solver.score(self.x[2000:], self.state, rng)
        self.assertGreater(spearmanr(pred, self.y[2000:]).statistic, 0.90)

    def test_corrected_fit_is_reproducible_given_rng(self):
        state = solver.fit(self.x[:2000], self.y[:2000], np.random.default_rng(99))
        rng = np.random.default_rng(14)
        np.testing.assert_allclose(solver.score(self.x[2000:], state, rng),
                                   solver.score(self.x[2000:], self.state, rng),
                                   atol=1e-12, rtol=1e-12)

    def test_vocabulary_never_contains_complete_sites(self):
        vocabularies = self.state[1]
        self.assertEqual(len(vocabularies), self.x.shape[1] - 1)
        for order, vocabulary in enumerate(vocabularies, 1):
            self.assertTrue(np.all(vocabulary >= 0))
            self.assertTrue(np.all(vocabulary < 4 ** order))


class CooperativeMotifTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(31).integers(0, 4, (40, 8), dtype=np.uint8)

    def test_spaced_contacts_are_strand_and_batch_invariant(self):
        features = solver._cooperative_motifs(self.x)
        reverse = solver._cooperative_motifs(3 - self.x[:, ::-1])
        np.testing.assert_array_equal(features.toarray(), reverse.toarray())
        for row in (0, 7, 23):
            single = solver._cooperative_motifs(self.x[row:row + 1])
            np.testing.assert_array_equal(features[row].toarray(), single.toarray())
        self.assertEqual(solver._cooperative_motifs(self.x[:0]).shape,
                         (0, features.shape[1]))

    def test_only_small_shared_contact_alphabets_are_used(self):
        features = solver._cooperative_motifs(self.x)
        # Eleven distinct gap geometries, each reading just three bases.
        self.assertEqual(features.shape, (len(self.x), 11 * 4 ** 3))
        np.testing.assert_allclose(np.asarray(features.sum(axis=1)).ravel(),
                                   np.full(len(self.x), features[0].sum()))
        stronger = solver._cooperative_motifs(self.x, triple_strength=1.0)
        np.testing.assert_allclose(stronger.toarray(), 2 * features.toarray())


class GeometryModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = np.random.default_rng(444).integers(0, 4, (300, 8), dtype=np.uint8)
        f = solver._geometry(cls.x)
        r = solver._geometry(3 - cls.x[:, ::-1])
        # This target tests geometry learning, not any particular DNA motif.
        cls.y = (f[:, 0] + r[:, 0]) / 2
        cls.state = solver._fit_geometry(cls.x[:240], solver._target(cls.y[:240]))

    def test_geometry_generalizes(self):
        pred = solver._score_geometry(self.x[240:], self.state)
        self.assertTrue(np.all(np.isfinite(pred)))
        self.assertGreater(spearmanr(pred, self.y[240:]).statistic, 0.75)

    def test_geometry_is_strand_and_batch_independent(self):
        x = self.x[240:250]
        pred = solver._score_geometry(x, self.state)
        single = np.concatenate([solver._score_geometry(s[None], self.state) for s in x])
        np.testing.assert_allclose(pred, single, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(pred, solver._score_geometry(3 - x[:, ::-1], self.state),
                                   atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(pred[::-1], solver._score_geometry(x[::-1], self.state),
                                   atol=1e-12, rtol=1e-12)

    def test_geometry_normalization_and_fit_are_reproducible(self):
        repeated = solver._fit_geometry(self.x[:240], solver._target(self.y[:240]))
        for first, second in zip(self.state, repeated):
            np.testing.assert_array_equal(first, second)
        mean, scale, coef = self.state
        self.assertTrue(np.all(np.isfinite(mean)))
        self.assertTrue(np.all(scale > 0))
        self.assertEqual(mean.shape, coef.shape)


class SmoothedDensityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(219)
        cls.x = rng.integers(0, 4, (350, 8), dtype=np.uint8)
        cls.calibration = solver._shuffle_controls(cls.x[:280], rng)
        cls.state = solver._fit_density(cls.x[:280], cls.calibration)

    def test_probabilities_are_smoothed_and_only_read_proper_words(self):
        logs, scale = self.state
        self.assertEqual(len(logs), self.x.shape[1] - 1)
        self.assertGreater(scale, 0)
        for order, table in enumerate(logs, 1):
            self.assertLess(order, self.x.shape[1])
            self.assertEqual(table.shape, (4 ** (order - 1), 4))
            self.assertTrue(np.all(np.isfinite(table)))
            np.testing.assert_allclose(np.exp(table).sum(axis=1), 1)
        # Calibration is fitted on controls, not on a future query batch.
        p = solver._score_density(self.calibration, self.state)
        self.assertAlmostEqual(float(p.std()), 1.0)

    def test_density_is_strand_and_batch_independent(self):
        x = self.x[280:290]
        pred = solver._score_density(x, self.state)
        single = np.array([solver._score_density(s[None], self.state)[0] for s in x])
        np.testing.assert_allclose(pred, single, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(pred, solver._score_density(3 - x[:, ::-1], self.state),
                                   atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(pred[::-1], solver._score_density(x[::-1], self.state),
                                   atol=1e-12, rtol=1e-12)
        self.assertEqual(solver._score_density(x[:0], self.state).shape, (0,))

    def test_sparse_contexts_follow_the_hierarchical_prior(self):
        measured = self.x[:2]
        logs, _ = solver._fit_density(measured, self.calibration)
        pool = np.concatenate([measured, 3 - measured[:, ::-1]])
        for order, table in enumerate(logs, 1):
            codes = solver._word_codes(pool.astype(np.int32), order)
            counts = np.bincount(codes.ravel(), minlength=4 ** order)
            counts = counts.reshape(4, -1).T
            backoff = (np.full((1, 4), 0.25) if order == 1
                       else np.exp(logs[order - 2])[np.arange(len(counts)) // 4])
            expected = (counts + 4.0 * backoff) / (counts.sum(axis=1)[:, None] + 4.0)
            np.testing.assert_allclose(np.exp(table), expected, rtol=1e-12)
            unseen = counts.sum(axis=1) == 0
            if unseen.any():
                np.testing.assert_allclose(np.exp(table)[unseen], backoff[unseen],
                                           rtol=1e-12)

    def test_density_never_reads_a_whole_site_even_for_shorter_inputs(self):
        short = self.x[:30, :4]
        calibration = self.calibration[:, :4]
        logs, scale = solver._fit_density(short, calibration)
        self.assertEqual(len(logs), short.shape[1] - 1)
        self.assertEqual(logs[-1].size, 4 ** (short.shape[1] - 1))
        self.assertTrue(np.isfinite(scale))
        self.assertTrue(np.all(np.isfinite(solver._score_density(short, (logs, scale)))))

    def test_fitting_is_reproducible_without_storing_sites(self):
        logs, scale = solver._fit_density(self.x[:280], self.calibration)
        self.assertEqual(scale, self.state[1])
        for first, repeated in zip(self.state[0], logs):
            np.testing.assert_array_equal(first, repeated)
        # Even extremely sparse contexts have finite, normalized probabilities.
        sparse_state = solver._fit_density(self.x[:2], self.calibration)
        self.assertIsNotNone(sparse_state)
        self.assertTrue(np.all(np.isfinite(solver._score_density(self.x, sparse_state))))


if __name__ == '__main__':
    unittest.main()
