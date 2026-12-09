"""Execute V4 cells transactionally; verify the signed F protocol before first access."""
import argparse, concurrent.futures, datetime, gzip, json, os, subprocess,time
from fractions import Fraction
from pathlib import Path
import numpy as np
import torch
from jims_matrix import *
from cell import CASES
from cell_jims import Cell,GAINS,simulate
from policy_registry import Controller
from shifts import rng_tables

class Plant(Cell):
    def __init__(self,*a,plan,**kw):
        super().__init__(*a,**kw)
        self.plan=plan;self.phase_edges=list(range(160,int(self.T)+1,160)) if self.reference else []
        self.phase_counts=[];self.obs_fee=np.zeros(3);self.max_busy=np.zeros(3,int)
    def tick(self,t):
        while len(self.phase_counts)<len(self.phase_edges) and self.phase_edges[len(self.phase_counts)]<=t:
            self.phase_counts.append([self.num[k] for k in ('qualified','delivered','arrived','read_done')])
        if t>self.last_t:
            for i,r in enumerate(self.busy):self.max_busy[i]=max(self.max_busy[i],len(self.busy[r]))
        super().tick(t)
    def row(self):
        d=super().row();p=self.plan
        bins=len(self.queue_area)
        price=self.pd.area/20 if p.control.startswith('PD-') else np.broadcast_to(p.price or (0.,0.,0.),(bins,3))
        d.update(peak_station_occupancy=self.max_busy.tolist(),decision_count=self.queried,
                 outside_decisions=self.outside,action_price_mean=(self.obs_fee/max(1,self.queried)).tolist(),
                 time_price_mean=price.mean(0).tolist(),duration=self.T)
        if self.reference:
            # Include events completed exactly at T in the final interval.
            self.phase_counts[-1]=[d[k] for k in ('Q','L','A','reads')]
            d['phase160_QLAR']=np.diff([[0]*4]+self.phase_counts,axis=0).tolist()
        if p.tag in ('ref00','campaign','burst','slow','ref11') and (p.control.startswith('PD-') or p.tag in ('ref00','campaign')):
            d['price20']=price.tolist();d['queue20']=(self.queue_area/20).tolist()
        if p.tag=='campaign':
            bound=read(OUT/'recovery_thresholds.json')[deployment_key(p)]
            inside=(price[:,0]<=bound[0])&(self.queue_area[:,0]/20<=bound[1])
            d['recovery']=[]
            for end,stop in ((800,960),(1280,1440)):
                sec=next(((i+3)*20-end for i in range(end//20,stop//20-2) if inside[i:i+3].all()),None)
                d['recovery'].append(dict(seconds=sec,censored=sec is None))
        assert 0<=d['Q']<=d['L']<=d['A'] and all(v<=c for v,c in zip(self.max_busy,p.capacity))
        return d

def deployment_key(p):return json.dumps([p.control,p.ids,p.price],separators=(',',':'))
def observe(shifts,orders,actions,priority,price):
    for s,fee in zip(shifts,price):s.obs_fee+=fee
def rows(p):
    with gzip.open(p.file(),'rt') as f:obj=json.load(f)
    if obj['key']!=p.key():raise ValueError('physical key mismatch')
    return obj['rows']
def compute(p):
    path=p.file()
    if path.is_file():return
    first,n=SPLIT[p.split];cfg=None
    case=CASES.get('busy_inf' if p.tag=='busy64' else p.tag)
    if case is not None and p.trays!=case[3]:
        cfg=(*case[:3],p.trays)
    use_online=p.control.startswith('PD-')
    samples=[Plant(s,p.tag,plan=p,gains=GAINS if use_online else None,capacity=p.capacity,cfg=cfg,calibrate=p.cal) for s in range(first,first+n)]
    rng_tables(first,n,samples[0].B)
    ctl=Controller(p.control,weights=str(OUT/'weights'),seeds=p.ids,recipe=p.recipe,static=p.price,action_price=p.action,priority_price=p.priority)
    tic=time.monotonic()
    values=simulate(samples,ctl,observe)
    assert [r['seed'] for r in values]==list(range(first,first+n))
    path.parent.mkdir(exist_ok=True,parents=True);temp=path.with_suffix('.tmp')
    with gzip.open(temp,'wt',compresslevel=3) as f:json.dump(dict(key=p.key(),seconds=time.monotonic()-tic,rows=values),f,separators=(',',':'),allow_nan=False)
    temp.replace(path)
def fit_prices():
    result={}
    for engine in ('MASC','LG-PPO'):
        scores={}
        for t in NOM:
            scores[t]=[sum(r['Q'] for r in rows(physical('V4V',t,'Pooled-SP-'+engine,price=v))) for v in CAND]
        total=[sum(Fraction(scores[t][i],50*(1+Fraction(480,int(CASES['busy_inf' if t=='busy64' else t][1])))) for t in CAL)/len(CAL) for i in range(len(CAND))]
        best=max(range(len(CAND)),key=total.__getitem__)
        result[engine]=dict(pooled=CAND[best],matched={t:CAND[max(range(len(CAND)),key=scores[t].__getitem__)] for t in NOM},candidate_total_Q=scores,normalized_objective=[str(v) for v in total],candidate_grid=CAND)
    dump(OUT/'selected_prices.json',result);return result
def finalize_validation(prices):
    thresholds={}
    for name,p in references(prices):
        r=rows(p);lim=[float(np.quantile([bin[0] for row in r for bin in row[k]],.95)) for k in ('price20','queue20')]
        thresholds[deployment_key(p)]=lim
    dump(OUT/'recovery_thresholds.json',thresholds)
    select_frontier()
def select_frontier():
    winners={}
    for engine in ('MASC','LG-PPO'):
        for t in CLOUD:
            candidates=[]
            for i,v in enumerate(GRID):
                selected=rows(physical('V4V',t,'Pooled-SP-'+engine,price=v));q=sum(r['Q'] for r in selected);l=sum(r['L'] for r in selected)
                if l and 100*q>=85*l:candidates.append((q,-i))
            winners[engine+'/'+t]=-max(candidates)[1] if candidates else None
    dest=OUT/'frontier_selected.json'
    if dest.exists():
        if read(dest)!=winners:raise RuntimeError('V4V frontier selection changed')
    else:dump(dest,winners)
def verify_lock():
    path=OUT/'PREREGISTRATION_LOCKED.json';sums=OUT/'preregistration.sha256'
    if not path.exists() or not sums.exists():raise RuntimeError('F release requires signed protocol and inputs')
    doc=read(path)
    for rel,h in doc['sha256'].items():
        if sha(ROOT/rel)!=h:raise RuntimeError('Lock mismatch '+rel)
    if sums.read_text().strip().split()[0]!=sha(path):raise RuntimeError('Protocol digest mismatch')
def jobs_run(pairs,workers,phase):
    pairs=list(pairs);plans=list(dict.fromkeys(p for _,p in pairs))
    if any(p.split=='F' for p in plans):verify_lock()
    (OUT/'resources').mkdir(exist_ok=True)
    with (OUT/'resources'/(phase+'.log')).open('a') as f:
        print(datetime.datetime.now(datetime.timezone.utc),file=f,flush=True)
        for cmd in [['free','-h'],['nvidia-smi']]:subprocess.run(cmd,stdout=f,check=True)
    avail=int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))
    workers=min(workers,len(os.sched_getaffinity(0)),max(1,(avail-8*1024**2)//(520*1024)))
    open_jobs=[p for p in plans if not p.file().exists()]
    print(phase,'logical',len(pairs),'physical',len(plans),'pending',len(open_jobs),'workers',workers,flush=True)
    if open_jobs:
        with concurrent.futures.ProcessPoolExecutor(workers) as pool:
            fs={pool.submit(compute,p):p for p in open_jobs}
            for i,f in enumerate(concurrent.futures.as_completed(fs),1):
                try:f.result()
                except Exception as e:raise RuntimeError(str(fs[f])) from e
                if i%40==0:print(phase,i,len(fs),flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=('trees','neural','refs','production'));ap.add_argument('--workers',type=int,required=True);a=ap.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if a.phase in ('trees','neural'):
        e='MASC' if a.phase=='trees' else 'LG-PPO';jobs_run(development([e]),a.workers,a.phase)
    elif a.phase=='refs':
        prices=fit_prices();jobs_run(references(prices),a.workers,a.phase);finalize_validation(prices)
    else:
        prices=read(OUT/'selected_prices.json');pairs=list(production(prices))
        for name,keys in [('J2',{'J2'}),('J2a',{'J2a_cal','J2a_cross','J2a_recipe'}),('J3',{'J3'}),('J4',{'J4','J4_PD'})]:
            jobs_run([(k,p) for k,p in pairs if k[0] in keys],a.workers,name)

if __name__=='__main__':main()
