"""Development-only whole-target tests on $TOX_POOL_FIT, not graded targets.

The reference reproduces the incoming model, including recognition/exposure
corrections and sample-aware regularization. Compare additive response curves.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import pickle
import time
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import solver
from molecular_features import matrix
from recognition_surfaces import describe as surfaces
from regional_cooperativity import describe as cooperativity


def predict(rows,state):
    return solver.score([r['aso'] for r in rows],[r['sugars'] for r in rows],
                        [r['backbone'] for r in rows],[r['m5c'] for r in rows],
                        state,np.random.default_rng(101))


def fit_parent(records):
    """Exact incoming solver, including local dimers, folds and its prior."""
    x,names=matrix(records)
    selected=[j for j,k in enumerate(names)
              if k.startswith(solver._BASE+solver._SURFACES+solver._COOPERATIVE+solver._CONTEXT+('halves:','position:'))]
    x=x[:,selected]; names=tuple(names[j] for j in selected)
    scale=StandardScaler().fit(x)
    amp=np.array([.3 if k.startswith(solver._SURFACES) else
                  .6 if k.startswith(solver._COOPERATIVE) else
                  .2 if k.startswith(solver._CONTEXT) else 1. for k in names])
    z=scale.transform(x)*amp
    y=np.array([r['y'] for r in records]); coef=np.zeros(len(names))
    for extra,strength,w in solver._VIEWS:
        keep=[j for j,k in enumerate(names) if k.startswith(solver._BASE+solver._SURFACES+solver._COOPERATIVE+solver._CONTEXT+extra)]
        p=sum(not names[j].startswith(solver._SURFACES+solver._COOPERATIVE+solver._CONTEXT) for j in keep)
        alpha=max(1.,len(records)*strength*(1+2*p/(len(records)+p))+.2*p)
        model=Ridge(alpha=alpha).fit(z[:,keep],y)
        coef[keep]+=w*model.coef_*amp[keep]/scale.scale_[keep]
    return {'names':names,'coef':coef,'mean':scale.mean_,'intercept':float(y.mean())}


def check_context(rows,state):
    ps=predict(rows,state)
    assert ps.shape==(len(rows),) and ps.dtype==np.float64 and np.isfinite(ps).all()
    ix=np.arange(0,len(rows),3)
    assert np.array_equal(ps[ix],predict([rows[i] for i in ix],state))
    assert np.array_equal(ps[::-1],predict(rows[::-1],state))
    if rows:
        r=rows[0]
        explanation=solver.explain(r['aso'],r['sugars'],r['backbone'],r['m5c'],state)
        assert np.isclose(sum(explanation.values()),ps[0],rtol=0,atol=1e-10)
    return ps


def check_descriptors():
    a='GGGGAAAATTTTCCCC'; b='GATCGATCGATCGATC'
    fa=surfaces(a,('DNA',)*16,('PS',)*15)
    fb=surfaces(b,('DNA',)*16,('PS',)*15)
    assert fa['cluster:whole_G_3']>fb['cluster:whole_G_3']
    po=surfaces(a,('DNA',)*16,('PO',)*15)
    assert all(v==0 for k,v in po.items() if k.startswith('sulfur_cluster:'))
    assert all(v==po[k] for k,v in fa.items() if k.startswith('cluster:'))
    wing=surfaces('AGG'+'A'*8+'GGA',('MOE',)*3+('DNA',)*8+('MOE',)*3,('PS',)*13)
    assert wing['cluster:wing_G_3']==0

    sugar=('MOE',)*5+('DNA',)*10+('MOE',)*4
    seq='A'*19
    core_edit=seq[:5]+'G'+seq[6:]
    wing_edit='G'+seq[1:]
    both='G'+seq[1:5]+'G'+seq[6:]
    f0,fg,fw,fb=[cooperativity(s,sugar) for s in (seq,core_edit,wing_edit,both)]
    assert len(f0)==9 and all(-1<=v<=1 for f in (f0,fg,fw,fb) for v in f.values())
    # A mixed finite difference is nonzero: this really is an interaction,
    # not extra copies of independently weighted core and wing counts.
    key='cooperative:gap_GC_wing_GC'
    assert np.isclose(fb[key]-fg[key]-fw[key]+f0[key],4/(10*9))
    # Wing placement/sugar edits change context even at fixed whole composition.
    moved=('MOE',)*6+('DNA',)*10+('MOE',)*3
    assert cooperativity(core_edit,sugar)!=cooperativity(core_edit,moved)
    # With no core or no wing there can be no core/wing cooperative surface.
    for su in (('DNA',)*19,('MOE',)*19,()):
        assert all(v==0 for v in cooperativity(seq,su).values())
    assert all(v==0 for v in cooperativity('',()).values())


def check_new_descriptors():
    from recognition_context import describe as context
    from conformational_exposure import describe as exposure, _pairing
    from unittest.mock import patch
    sugar=('MOE',)*5+('DNA',)*10+('MOE',)*4
    a='AAAAC'+'G'*10+'TAAA'
    f=context(a,sugar)
    assert len(f)==80 and all(v>=0 for v in f.values())
    # Neither a junction nor a fictitious bond between the wings gets counted.
    assert f['localpair:wing5_CG']==f['localpair:wing3_CT']==0
    assert f['localpair:gap_first_GG']==3
    assert f['localpair:gap_middle_GG']==3
    assert f['localpair:gap_last_GG']==3
    assert sum(v for k,v in f.items() if ':wing5_' in k)==4
    moved=('MOE',)*6+('DNA',)*10+('MOE',)*3
    assert context(a,sugar)!=context(a,moved)
    assert all(v==0 for v in context('',()).values())
    # Simulate toolkit misses, bad arrays, errors, and a successful ensemble.
    sequence='ACGT'
    for response in (None,{}, {'per_base_unpaired_prob':[float('nan')]*4},
                     {'per_base_unpaired_prob':[.5]}):
        _pairing.cache_clear(); exposure.cache_clear()
        with patch('core.api.fold',return_value=response):
            assert all(v==0 for v in exposure(sequence,('DNA',)*4).values())
    _pairing.cache_clear(); exposure.cache_clear()
    with patch('core.api.fold',side_effect=RuntimeError('tool unavailable')):
        assert all(v==0 for v in exposure(sequence,('DNA',)*4).values())
    _pairing.cache_clear(); exposure.cache_clear()
    with patch('core.api.fold',return_value={'per_base_unpaired_prob':[0.,.25,.5,1.]}):
        f=exposure(sequence,('MOE','DNA','DNA','MOE'))
        assert f['paired:whole_A']==1 and f['paired:gap_C']==.75
        assert f['paired:wing_G']==0 and f['paired:gap_G']==.5
    _pairing.cache_clear(); exposure.cache_clear()


def check_response_curves():
    from additive_response import fit_curves, predict_row, contributions
    names=('chem:PS_total','seq1:gap_G','position:excluded')
    x=np.column_stack((np.repeat(np.arange(6),10),np.tile(np.arange(10),6),np.arange(60)))
    y=3*(x[:,0]>=3)+2*(x[:,1]>=5)
    state=fit_curves(x,y,names)
    assert len(state['features'])>0 and set(state['columns'])=={0,1}
    repeated=fit_curves(x,y,names)
    for key in ('columns','features','thresholds','left','right'):
        assert np.array_equal(state[key],repeated[key])
    for row in x:
        base,cols,terms=contributions(row,state)
        assert base+terms.sum()==predict_row(row,state)
        # Changing a descriptor excluded from the curves cannot change them.
        edited=row.copy(); edited[2]+=100
        assert predict_row(edited,state)==predict_row(row,state)
    # With other properties fixed, a one-property intervention has exactly the
    # same effect regardless of the value of a different property (additivity).
    a=np.array([0,0,0]); b=np.array([5,0,0]); c=np.array([0,9,0]); d=np.array([5,9,0])
    assert np.isclose(predict_row(b,state)-predict_row(a,state),
                      predict_row(d,state)-predict_row(c,state))
    for xx,yy in ((x[:1],y[:1]),(x[:19],y[:19]),(np.ones_like(x),y),(x,np.ones(60))):
        st=fit_curves(xx,yy,names)
        assert len(st['features'])==0 and np.isfinite(predict_row(xx[0],st))
    for threshold,feature in zip(state['thresholds'],state['features']):
        left=x[:,state['columns'][feature]]<=threshold
        assert min(left.sum(),(~left).sum())>=10


def main():
    check_response_curves()
    with open(os.environ['TOX_POOL_FIT'],'rb') as f: records=pickle.load(f)['records']
    groups=np.array([r['group'] for r in records]); gs=np.unique(groups)
    started=time.time(); matrix(records)
    # Sampling stability on the same development genes, NOT an independent
    # estimate of performance on unseen targets or on the graded instances.
    for fraction in (1.,.6,.3,.1,.03):
        seeds=(0,) if fraction==1. else tuple(range(71,83))
        results={'parent':[],'revised':[]}
        for seed in seeds:
            mask=np.random.default_rng(seed).random(len(records))<fraction
            for group in gs:
                tr=[r for i,r in enumerate(records) if mask[i] and groups[i]!=group]
                te=[r for i,r in enumerate(records) if groups[i]==group]
                for label,state in (('parent',fit_parent(tr)),
                                    ('revised',solver.fit(tr,np.random.default_rng(seed)))):
                    ps=predict(te,state)
                    rho=spearmanr([r['y'] for r in te],ps).statistic
                    results[label].append((group,rho))
        for label,values in results.items():
            cs=[np.mean([v for gg,v in values if gg==g]) for g in gs]
            instance_median=float(np.median([v for _,v in values]))
            print('share',fraction,label,'group_mean_median',round(float(np.median(cs)),4),
                  'instance_median',round(instance_median,4),'mean',round(float(np.mean(cs)),4),
                  'groups',np.round(cs,3),flush=True)

    fit_started=time.time(); state=solver.fit(records,np.random.default_rng(0)); fit_seconds=time.time()-fit_started
    score_started=time.time(); check_context(records,state); score_seconds=time.time()-score_started
    for rows in ([],records[:1],records[:7]): check_context(rows,state)
    for edge_state in (None,solver.fit(records[:1],np.random.default_rng(0)),state):
        assert np.isfinite(solver.score(['','G','ACTG','AC'],[None,[],None,['F','cEt']],
                            [None,[],None,['PO']],[None,[],None,[0,1]],edge_state,np.random.default_rng(0))).all()
        check_context(records[:10],edge_state)
    assert solver.fit([],np.random.default_rng(0)) is None
    invalid=[dict(records[0],y=v) for v in (None,'bad',float('nan'),float('inf'))]
    assert solver.fit(invalid,np.random.default_rng(0)) is None
    filtered=solver.fit(invalid+records[:20],np.random.default_rng(0))
    valid=solver.fit(records[:20],np.random.default_rng(0))
    assert np.array_equal(predict(records[:10],filtered),predict(records[:10],valid))
    relabeled=solver.fit([dict(r,group=-17) for r in records],np.random.default_rng(0))
    assert np.array_equal(predict(records[:30],state),predict(records[:30],relabeled))
    repeated=solver.fit(records,np.random.default_rng(0))
    assert np.array_equal(predict(records[:30],state),predict(records[:30],repeated))
    before=predict(records[:30],state)
    solver.fit(records[::7],np.random.default_rng(99))
    assert np.array_equal(before,predict(records[:30],state))
    record=records[0]; all_ps=dict(record,backbone=['PS']*(len(record['aso'])-1))
    all_po=dict(record,backbone=['PO']*(len(record['aso'])-1))
    assert predict([all_ps],state)[0]!=predict([all_po],state)[0]
    assert 'gap_wing_recognition_context' in solver.explain(record['aso'],record['sugars'],record['backbone'],record['m5c'],state)
    assert 'fold_sequestered_base_correction' in solver.explain(record['aso'],record['sugars'],record['backbone'],record['m5c'],state)
    assert 'boundary_relative_dinucleotide_recognition' in solver.explain(record['aso'],record['sugars'],record['backbone'],record['m5c'],state)
    check_descriptors()
    check_new_descriptors()
    print('Contract and descriptor checks passed; cached fit_s',round(fit_seconds,3),
          'score_and_context_checks_s',round(score_seconds,3),'total_s',round(time.time()-started,2),flush=True)

if __name__=='__main__': main()
