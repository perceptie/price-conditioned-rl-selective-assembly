import csv,gzip,itertools,json
from collections import defaultdict
from pathlib import Path
from fractions import Fraction
from functools import lru_cache
from dataclasses import dataclass
import numpy as np
from statistics_exact import signed_rank,holm
def boot_size(n):
    return np.random.default_rng(209174+n).multinomial(n,np.full(n,1/n),size=10000).astype(float)
@lru_cache(None)
def boot(n):return boot_size(n)
def ci(x):
    a=np.asarray(x);x=a[np.isfinite(a)]
    return np.quantile(x,[.025,.975]).tolist() if len(x) else (None,None)
def ratio(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b!=0)
@dataclass
class Sample:
    q:np.ndarray
    delivered:np.ndarray
    scale:int=1
    def __post_init__(self):
        M=boot(len(self.q))
        self.y=self.q.sum()/self.delivered.sum() if self.delivered.sum() else None
        self.mean=self.q.mean()/self.scale
        self.bq=M@self.q.astype(float)/len(self.q)/self.scale
        self.by=ratio(M@self.q.astype(float),M@self.delivered.astype(float))
def sample(rows):
    assert [int(r['seed']) for r in rows]==list(range(int(rows[0]['seed']),int(rows[0]['seed'])+200))
    return Sample(*[np.array([int(r[k]) for r in rows]) for k in ['qualified','delivered']])
def name(p,m):
    if m=='base':return {'LG':'LG-PPO-Cell','MASC':'MASC-Cell','Rolling-Joint':'Rolling-Joint'}[p]
    return ('SP-MASC' if p=='tree' else 'SP-LG-PPO '+p)+' ('+{'pd':'PD-Online','fluid':'fluid-UB','static-pooled':'static-pooled','eq':'eq'}[m]+')'
def summary(fam,tag,order,n,a):
    lo,hi=ci(a.bq);yl,yh=ci(a.by)
    return dict(experiment=fam,regime=tag,order=order,policy=n,shifts=len(a.q),qualified_unit='qualified per order' if fam=='E3b' else 'qualified per shift',qualified_mean=a.mean,qualified_lo=lo,qualified_hi=hi,
                delivered_total=int(a.delivered.sum()),qualified_total=int(a.q.sum()),Y=a.y,Y_lo=yl,Y_hi=yh,
                zero_delivery_clusters=int((a.delivered==0).sum()),positive_delivery_clusters_below_beta=int(((a.delivered>0)&(20*a.q<17*a.delivered)).sum()))
HMODES={'pd':'SP-MASC (PD-Online)','rate':'MASC-Cell','pure':'Pure-Zero-Price MASC'}
ONLINE='SP-MASC (PD-Online)'
POOLED='SP-MASC (static-pooled)'

def read(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',newline='') as f:return list(csv.DictReader(f))
def write(path,records):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,records[0]);w.writeheader();w.writerows(records)
def groups(rows):
    cells=defaultdict(list)
    for r in rows:
        e,t,o,p,m=(r[k] for k in ('experiment','regime','permutation','policy','pricing'))
        if e=='K12':continue
        if e=='E6':controller=HMODES[p]
        elif m=='prior-pd':controller='SP-MASC prior PD'
        else:controller=name(p,m)
        cells[e,t,o,controller].append(r)
    return {key:sample(sorted(v,key=lambda r:int(r['seed']))) for key,v in cells.items()}
def causal(records, destination):
    indexed=defaultdict(list)
    for r in records:indexed[r['batch'],r['condition']].append(r)
    marginals=[];contrasts=[]
    for batch in ['original','holdout','fresh']:
        d={c:groups(indexed[batch,c]) for c in ['shared','isolated']}
        for c,items in d.items():
            assert len(items)==72
            for (e,t,o,p),s in sorted(items.items()):
                marginals.append(dict(batch=batch,condition=c,**summary(e,t,o,p,s)))
        for t in ('sensor16','sensor32','spread16','spread32'):
            easy,hard=('AANN','NNAA') if t.startswith('sensor') else ('LLHH','HHLL')
            for mode,p in HMODES.items():
                delta={c:items['E6',t,easy,p].q-items['E6',t,hard,p].q for c,items in d.items()}
                delta['interaction']=delta['shared']-delta['isolated']
                for estimand,vec in delta.items():
                    # Apply a single common shift weight to all four potential outcomes.
                    mean=Fraction(int(vec.sum()),len(vec))
                    lo,hi=ci(boot(len(vec))@vec.astype(float)/len(vec))
                    pv,nz=signed_rank([int(x) for x in vec])
                    fam='secondary PD' if mode=='pd' else 'primary rate and pure'
                    contrasts.append(dict(batch=batch,family=fam,estimand=estimand,regime=t,policy=p,easy=easy,hard=hard,
                            delta=float(mean),delta_exact=str(mean),ci_low=lo,ci_high=hi,paired_clusters=len(vec),nonzero_pairs=nz,p_fraction=pv))
    for batch,f,estimand in sorted({(r['batch'],r['family'],r['estimand']) for r in contrasts}):
        holm([r for r in contrasts if (r['batch'],r['family'],r['estimand'])==(batch,f,estimand)])
    write(destination/'e6_causal_summary.csv',marginals)
    write(destination/'e6_causal_paired.csv',contrasts)

def export_from_simulator(scenarios, OUT, BASE, FROZEN):
    """Build the inputs from a prior simulation directory, when available."""
    records=[]
    for split,start,case,route,B,mode,condition in scenarios():
        path=OUT/f'{split}_{case}{B}_{route}_{mode}_{condition}.csv'
        for row in read(path):
            records.append(dict(experiment='E6',regime=case+str(B),permutation=route,policy=mode,pricing='',condition=condition,
                                batch={'O':'original','H':'holdout','F':'fresh'}[split],
                                **{k:row[k] for k in ('seed','qualified','delivered','arrived','admitted','backlog','aborted','in_flight','reads','arrival_stream_sha256')}))
    assert len(records)==86400
    with gzip.open(BASE/'e6_causal_shift_counts.csv.gz','wt',newline='') as f:
        w=csv.DictWriter(f,records[0]);w.writeheader();w.writerows(records)
    causal(records, BASE)
    out={}
    for fn in ('e6_causal_summary.csv','e6_causal_paired.csv'):
        fresh=read(BASE/fn);old=read(FROZEN/'rev1'/fn)
        compare=[r for r in fresh if r['batch']!='fresh']
        assert compare==old,(fn,len(compare),len(old))
        out[fn]=dict(total=len(fresh),historical_exact=len(compare),fresh=len(fresh)-len(compare))
    (BASE/'r6_statistics.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Rebuild the routing comparisons from the archived shift counts.")
    parser.add_argument('--out', type=Path, required=True, help="New directory for both CSVs")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parents[1]/'data/benchmarks/e6_causal_shift_counts.csv.gz'
    causal(read(source), args.out)
