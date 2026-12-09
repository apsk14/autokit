"""Mechanistic tests only: no invented or held-out assay measurements."""
import unittest
from unittest.mock import patch
import numpy as np
from nucleation import nucleation_features
import aso_features as F


class NucleationTests(unittest.TestCase):
    def test_contiguous_seed_differs_from_scattered_open_bases(self):
        clustered = [.9]*5 + [.01]*5
        scattered = [.9,.01]*5
        def describe(p):
            return nucleation_features('A'*10,['DNA']*10,None,0,{},p,None)
        a,b = describe(clustered),describe(scattered)
        self.assertAlmostEqual(np.mean(clustered),np.mean(scattered))
        self.assertLess(a['nucleation_site_seed_cost5'],b['nucleation_site_seed_cost5'])
        self.assertGreater(a['nucleation_site_run0.5'],b['nucleation_site_run0.5'])

    def test_cleavage_uses_reversed_sugars_and_both_bond_partners(self):
        # RNA-order DNA gap is positions 2..6; only bonds 2..5 qualify.
        sugars=['MOE']+['DNA']*5+['cEt']*2
        p=np.arange(1,9)/10
        c=np.array([10.,10.,-.5,-.4,-.3,-.2,10.,10.])
        f=nucleation_features('A'*8,sugars,None,0,{},p,c)
        self.assertAlmostEqual(f['cleavage_q50'],-.35)
        self.assertAlmostEqual(f['cleavage_accessible_mean'],np.average(c[2:6],weights=p[2:6]))
        self.assertAlmostEqual(f['nucleation_gap_q50'],.5)

    def test_seeds_do_not_bridge_wings_or_interrupted_gap(self):
        sugars=['MOE']*3+['DNA']*5+['cEt']*3
        f=nucleation_features('A'*11,sugars,None,0,{},[.9]*11,None)
        self.assertTrue(np.isnan(f['nucleation_wings_seed_cost5']))
        self.assertEqual(f['nucleation_wings_run0.5'],3)
        sugars[5]='MOE'
        f=nucleation_features('A'*11,sugars,None,0,{},[.9]*11,None)
        self.assertTrue(np.isnan(f['nucleation_gap_seed_cost3']))
        self.assertEqual(f['nucleation_gap_run0.5'],2)

    def test_window_edges_do_not_wrap_around(self):
        w='AAAACCCCGGGG'
        f=nucleation_features('A'*4,['DNA']*4,w,0,{},[.5]*4,None)
        self.assertTrue(np.isnan(f['flank_upstream10_G']))
        self.assertEqual(f['flank_downstream10_C'],.5)
        self.assertEqual(f['flank_downstream10_G'],.5)

    def test_optional_values_preserve_the_schema(self):
        empty=nucleation_features('',[],None,0,{},None,None)
        missing=nucleation_features('ACGU',['DNA']*4,None,0,
                                    dict(per_base_unpaired_prob=None,per_base_entropy=None),None,None)
        self.assertEqual(set(empty),set(missing))
        with patch.object(F,'call',return_value=None):
            x,names=F.matrix([dict(aso='ACGU',target=None),dict(aso='',target={})])
        self.assertTrue(np.isfinite(x[:,names.index('length')]).all())
        self.assertIn('nucleation_site_seed_cost5',names)


if __name__=='__main__':unittest.main()
