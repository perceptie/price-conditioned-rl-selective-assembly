"""Small analytic checks on paired resampling and the empirical frontier."""
import json,tempfile
from pathlib import Path
import numpy as np
from frontier import GRID
from frontier_summary import summarize
from stats_jims import paired,two_way,adjust_families
if __name__=='__main__':
    a=np.array([[0,0],[1,2],[2,2],[0,1]])
    b=np.array([[0,0],[0,2],[1,2],[0,1]])
    effect=paired(a,b);assert effect['delta']==.5 and effect['bca95'] is not None
    y=paired(a,b,'Y');np.testing.assert_allclose(y['delta'],.4);assert y['rank_pairs']==3
    fits=np.repeat(a[None],5,axis=0)
    same=two_way(fits,fits,metric='Y')
    assert same['interval']==[0.,0.] and same['mean']==0.
    missing = fits.copy()
    missing[1] = 0
    undefined = two_way(fits, missing, metric='Y')
    assert undefined['mean'] is None and undefined['interval'] is None
    assert undefined['per_seed'][1] is None and 0 < undefined['invalid_replicates'] < 10000
    rows=[dict(**r,split='S',family='synthetic') for r in (effect,y)]
    adjust_families(rows);assert all(r['family_size']==1 for r in rows)
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for i,rho in enumerate(GRID):
            shifts=[dict(seed=s,Q=int(i==0),L=int(i<119),system_wip=1.,delivered_cycle_sum=1.,inspection_util=.5) for s in range(4)]
            (folder/f'fixture_tree_{i:03}.json').write_text(json.dumps(dict(station_price=rho,shifts=shifts)))
        table=summarize(folder,'fixture','tree',16)
        assert table[0]['nondominated'] and table[0]['bootstrap_frontier_frequency']==1 and table[-1]['no_delivery']
        assert sum(r['nondominated'] for r in table)==1
    Path('results/verification').mkdir(parents=True, exist_ok=True)
    Path('results/verification/statistics_frontier_check.json').write_text(json.dumps(dict(paired_Q=.5,pooled_Y=.4,paired_ratio_denominator=3,grid_points=120,bootstrap_fixture=True)))
