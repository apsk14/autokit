import unittest
import numpy as np
from sklearn.utils.parallel import _get_threadpool_controller
from sequence_response import descriptors,design,fit_sequence,predict_sequence
from solver import training_targets


class SequenceResponseTests(unittest.TestCase):
    @staticmethod
    def records():
        rng=np.random.default_rng(4)
        records=[]
        for i in range(72):
            s=''.join(rng.choice(list('ACGU'),16))
            wing='MOE' if i//12%2 else 'cEt'
            records.append(dict(aso=s,sugars=[wing]*3+['DNA']*10+[wing]*3,
                                screen_id=str(i//12),y=float(s.count('U')-s.count('G'))))
        return records

    def test_chemistry_contrast_shares_sequence(self):
        r=self.records()[0]
        a=descriptors(dict(r,sugars=['cEt']*3+['DNA']*10+['cEt']*3))
        b=descriptors(dict(r,sugars=['MOE']*3+['DNA']*10+['MOE']*3))
        for key,value in a.items():
            self.assertAlmostEqual(b[key],-value if key.startswith('chem:') else value)
        self.assertFalse(any(k.startswith('chem:whole:') and len(k.split(':')[-1])==4 for k in a))

    def test_mixed_wings_keep_their_own_chemistry(self):
        r=dict(aso='AAAACCCCGGGGUUUU',sugars=['MOE']*3+['DNA']*10+['cEt']*3)
        f=descriptors(r)
        self.assertLess(f['chem:fivewing:A'],0)
        self.assertGreater(f['chem:threewing:U'],0)
        self.assertEqual(f['chem:whole:A'],0)

    def test_gap_pairs_do_not_cross_modifications(self):
        r=dict(aso='AAAAAAAAAAAAAAAA',sugars=['MOE']*3+['DNA']*10+['MOE']*3)
        all_dna=descriptors(r)
        broken=list(r['sugars']);broken[7]='MOE'
        interrupted=descriptors(dict(r,sugars=broken))
        self.assertIn('gap54:AA',all_dna)
        self.assertNotIn('gap54:AA',interrupted)
        self.assertNotIn('gap30:AA',interrupted)

    def test_sparse_centering_matches_explicit_pairwise_ridge(self):
        records=self.records()
        y,w,groups=training_targets(records)
        x,_=design(records)
        raw=x.toarray()
        centered=raw.copy()
        for ix in groups.values():centered[ix]-=centered[ix].mean(axis=0)
        scale=np.maximum(np.sqrt(np.mean(centered**2,axis=0)),.04)
        a=centered/scale*np.sqrt(w)[:,None]
        target=y*np.sqrt(w)
        alpha=max(100.,len(records)*.025)
        with _get_threadpool_controller().limit(limits=2):
            state=fit_sequence(records,y,w,groups)
            expected=(a.T@np.linalg.solve(a@a.T+alpha*np.eye(len(a)),target))/scale
        np.testing.assert_allclose(state['coefficient'],expected,atol=4e-5,rtol=3e-3)
        pred=predict_sequence(records,state)
        self.assertTrue(np.isfinite(pred).all())
        for ii in ([1,18,44],[44],[44,18,1]):
            np.testing.assert_array_equal(predict_sequence([records[i] for i in ii],state),pred[ii])
        self.assertEqual(predict_sequence([],state).shape,(0,))
        # Cross the sparse construction's block boundary as well.
        bulk=predict_sequence(records*30,state)
        np.testing.assert_array_equal(bulk,np.tile(pred,30))

    def test_joint_physical_and_sequence_ridge(self):
        records=self.records()
        y,w,groups=training_targets(records)
        x,_=design(records)
        context=np.random.default_rng(7).normal(size=(len(records),3))
        context[::5,1]=np.nan
        means=np.nanmean(context,axis=0)
        filled=np.where(np.isfinite(context),context,means)
        raw=np.column_stack([x.toarray(),filled])
        centered=raw.copy()
        for ix in groups.values():centered[ix]-=centered[ix].mean(axis=0)
        scale=np.maximum(np.sqrt(np.mean(centered**2,axis=0)),.04)
        scale[:x.shape[1]]*=np.sqrt(.025/.015)
        scale[x.shape[1]:]=np.maximum(filled.std(axis=0),.03)
        a=centered/scale*np.sqrt(w)[:,None]
        with _get_threadpool_controller().limit(limits=2):
            state=fit_sequence(records,y,w,groups,context=context)
            expected=(a.T@np.linalg.solve(a@a.T+100*np.eye(len(a)),y*np.sqrt(w)))/scale
        actual=np.r_[state['coefficient'],state['context_coefficient']]
        np.testing.assert_allclose(actual,expected,atol=5e-5,rtol=4e-3)
        prediction=predict_sequence(records,state,context=context)
        np.testing.assert_allclose(prediction,np.sum(raw*expected,axis=1),atol=2e-4)
        ii=[2,37,69]
        np.testing.assert_array_equal(predict_sequence([records[i] for i in ii],state,context=context[ii]),prediction[ii])

    def test_integrated_scorer_is_pointwise(self):
        from unittest.mock import patch
        import solver
        records=self.records()
        rng=np.random.default_rng(12)
        x=rng.normal(size=(len(records),4)).astype(np.float32)
        state=solver.fit_models(x,records,list('abcd'),seed=19)
        y,w,groups=training_targets(records)
        with _get_threadpool_controller().limit(limits=2):
            state['sequence']=fit_sequence(records,y,w,groups,context=x)
        lookup={r['aso']:i for i,r in enumerate(records)}
        def fake_matrix(rr,names=None):
            return x[[lookup[r['aso']] for r in rr]],list('abcd')
        def predict(ii):
            rr=[records[i] for i in ii]
            with patch('solver.matrix',side_effect=fake_matrix):
                return solver.score([r['aso'] for r in rr],[r['sugars'] for r in rr],
                                    None,None,None,state,rng)
        whole=predict(list(range(len(records))))
        for ii in ([1,42,10],[42],[10,42,1]):
            np.testing.assert_array_equal(predict(ii),whole[ii])

    def test_missing_and_nonstandard_inputs(self):
        rr=[{},dict(aso=''),dict(aso='NNTG',sugars=[]),dict(aso='ACGU',sugars=['MOE']*4)]
        x,vocab=design(rr)
        self.assertEqual(x.shape,(4,len(vocab)))
        self.assertTrue(np.isfinite(x.data).all())
        self.assertIsNone(fit_sequence(rr,np.zeros(4),np.zeros(4),{'one':list(range(4))}))

if __name__=='__main__':unittest.main()
