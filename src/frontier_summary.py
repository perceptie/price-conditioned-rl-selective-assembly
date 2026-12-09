"""Pareto status with common shift-bootstrap weights over every price point."""
import argparse,json
from pathlib import Path
import numpy as np
from frontier import GRID,pareto
from stats_jims import weights
def summarize(folder,tag,engine,reps=10000):
    paths=[folder/f'{tag}_{engine}_{i:03}.json' for i in range(len(GRID))]
    counts=[];seeds=None;records=[]
    for coord,path in zip(GRID,paths,strict=True):
        obj=json.loads(path.read_text());assert list(coord)==obj['station_price']
        rows=obj['shifts'];ids=[r['seed'] for r in rows]
        if seeds is None:seeds=ids
        if ids!=seeds or len(set(ids))!=len(ids):raise ValueError('unpaired grid')
        counts.append([[r[k] for k in ('Q','L','system_wip','delivered_cycle_sum','inspection_util')] for r in rows])
    data=np.array(counts)
    def objectives(w):
        agg=np.einsum('bs,gsk->bgk',w,data,optimize=True);q,l,wip,flow,util=np.moveaxis(agg,2,0)
        with np.errstate(invalid='ignore',divide='ignore'):return np.stack((-q/len(seeds),1-q/l,wip/len(seeds),flow/l,util/len(seeds)),axis=2)
    point=objectives(np.ones((1,len(seeds))))[0]
    flag=pareto(point);nondom=np.zeros(len(GRID));valid=np.zeros(len(GRID))
    for block in np.array_split(weights(len(seeds),reps),max(1,(reps+99)//100)):
        obs=objectives(block)
        for one in obs:
            valid+=np.isfinite(one).all(1);nondom+=pareto(one)
    for i,coord in enumerate(GRID):
        vals=point[i].copy();vals[0]*=-1
        records.append(dict(price=coord,Q=vals[0],defect=float(vals[1]) if np.isfinite(vals[1]) else None,
                            system_wip=vals[2],flow_time=float(vals[3]) if np.isfinite(vals[3]) else None,
                            inspection_util=vals[4],no_delivery=bool(data[i,:,1].sum()==0),nondominated=flag[i],
                            bootstrap_frontier_frequency=nondom[i]/reps,valid_replicates=int(valid[i])))
    return records
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('tag');p.add_argument('engine');p.add_argument('--reps',type=int,default=10000)
    a=p.parse_args();out=summarize(a.folder,a.tag,a.engine,a.reps)
    (a.folder/f'{a.tag}_{a.engine}_pareto.json').write_text(json.dumps(out,allow_nan=False))
