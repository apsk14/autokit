"""Synthetic tests of coordinates and processing, not efficacy measurements."""
import unittest
import numpy as np
from target_context import site_offset, processing_features


class ContextTests(unittest.TestCase):
    def test_complement_and_truncated_window(self):
        aso = 'ACGUAC'
        site = 'GUACGU'
        for left, right in ((150, 150), (17, 150), (150, 13)):
            w = 'A'*left + site + 'C'*right
            t = {'substrate':'pre_mRNA', 'binding_in_pre_mrna':(left,left+6)}
            self.assertEqual(site_offset(aso,w,t),left)

    def test_repeated_site_uses_coordinates(self):
        t = {'substrate':'pre_mRNA', 'binding_in_pre_mrna':(8,14)}
        self.assertEqual(site_offset('ACGUAC', 'GUACGUAAGUACGU', t), 8)

    def test_intron_geometry(self):
        t = {'binding_in_pre_mrna':(120,140), 'exons_in_pre_mrna':[(0,100),(200,300)]}
        f = processing_features('A'*20,t)
        self.assertAlmostEqual(f['processing_intron_loglength'], np.log1p(100))
        self.assertAlmostEqual(f['processing_donor_logdistance'], np.log1p(20))
        self.assertAlmostEqual(f['processing_acceptor_logdistance'], np.log1p(60))
        self.assertAlmostEqual(f['processing_intron_fraction'],.3)
        self.assertTrue(np.isnan(f['processing_exon_loglength']))

    def test_terminal_exon_and_boundary(self):
        t = {'binding_in_pre_mrna':(190,210), 'exons_in_pre_mrna':[(0,100),(200,300)]}
        f = processing_features('A'*20,t)
        self.assertEqual(f['processing_terminal_exon'],1.)
        self.assertEqual(f['processing_junction_overlap'],1.)
        self.assertEqual(f['processing_exon_edge_logdistance'],0.)

    def test_coordinates_and_identifiers_are_not_features(self):
        first = {'binding_in_pre_mrna':(120,140), 'exons_in_pre_mrna':[(0,100),(200,300)], 'gene':'first'}
        second = {'binding_in_pre_mrna':(1120,1140), 'exons_in_pre_mrna':[(1000,1100),(1200,1300)], 'gene':'unseen'}
        a = processing_features('A'*20,first)
        b = processing_features('A'*20,second)
        self.assertEqual(set(a),set(b))
        np.testing.assert_allclose(list(a.values()),list(b.values()),equal_nan=True)

    def test_processing_missing_or_malformed(self):
        for target in (None, {}, {'binding_in_pre_mrna':(np.nan,3), 'exons_in_pre_mrna':[(0,10)]}):
            self.assertTrue(all(np.isnan(v) for v in processing_features('ACGU',target).values()))


if __name__ == '__main__':
    unittest.main()
