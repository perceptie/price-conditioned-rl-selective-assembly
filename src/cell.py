import csv, heapq, math, time
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.special import ndtri
import torch
import ariac_cell_sim as sim
from evaluate import uniform
from shifts import Shift, CONFIGS, rng_tables
from control import decide,pack

from pd_controller import PDController, RES
CASES=dict(CONFIGS,burst=(480.,12.,32,3),slow=(480.,12.,32,3),cv16=(480.,12.,16,3),cv32=(480.,12.,32,3),large_busy=(480.,12.,16,12),large_over=(480.,8.,16,12))

def arrivals(seed,T):
    # Invert the integrated hazard using the same unit-exponential shocks.
    t=0.;out=[]
    for key in range(10000):
        v=-math.log(float(uniform(seed,key,0,0,0,4)))
        for edge,gap in ((160,35),(320,6),(T,12)):
            if t>=edge:continue
            mass=(edge-t)/gap
            if v<=mass:
                t+=v*gap;out.append(t);break
            t=edge;v-=mass
        else:return out
    raise AssertionError('arrival loop')

class Cell(Shift):
    def __init__(self,seed,tag,gains,track=False):
        self.tag=tag
        self.pd=PDController(gains,track) if gains is not None else None
        self.history=self.pd.area if self.pd else None
        self.cv=.35 if tag=='slow' else .50 if tag in ('cv16','cv32') else 0.
        super().__init__(seed,CASES[tag],arrival_override=arrivals(seed,480) if tag=='burst' else None)
    def price(self):
        return self.pd.prices(self.resources)
    def tick(self,t):
        if self.pd is not None:
            self.pd.advance(t,self.busy,self.resources)
    def advance(self):
        while self.queue and self.queue[0][0]<=self.T:
            t,_,kind,key,payload=heapq.heappop(self.queue);self.tick(t);self.now=t
            if kind=='arrival':
                self.num['arrived']+=1;self.backlog.append((key,t));self.fill()
                if self.arrival_override is None:
                    dt=-self.gap*math.log(float(sim.uniform(self.seed,key,0,0,0,4)))
                    self.schedule(t+dt,'arrival',key+1)
                elif key<len(self.arrival_override):self.schedule(self.arrival_override[key],'arrival',key+1)
            elif kind=='complete':self.complete(self.orders[key],payload)
            else:return self.orders[key]
        self.tick(self.T);return None
    def start(self,res):
        if not self.cv:return super().start(res)
        if self.busy[res] or not self.resources[res]:return
        queue=self.resources[res];i=max(range(len(queue)),key=lambda j:self.orders[queue[j][0]].priority)
        key,job,_=queue[i];del queue[i];o=self.orders[key]
        mean=2.4 if self.tag=='slow' and job=='read' and self.now>=240 else sim.DURATION[job]
        # Independent channels 2,3,5,6 distinguish operations. Stage/candidate
        # and read ordinal retain the same physical draw across policies.
        channel={'read':2,'place':3,'recycle':5,'finish':6}[job]
        u=service_draw(self.seed,key,o.r,o.j,o.n+1 if job=='read' else 0,channel)
        sigma=math.sqrt(math.log1p(self.cv*self.cv))
        end=self.now+mean*math.exp(sigma*u-.5*sigma*sigma)
        self.busy[res]=(key,job);self.util[res]+=min(self.T,end)-self.now
        self.schedule(end,'complete',key,job)

@lru_cache(maxsize=150000)
def service_draw(seed,key,stage,candidate,read,channel):
    return float(ndtri(uniform(seed,key,stage,candidate,read,channel)))

BASE={'MASC':'MASC-Cell','LG':'LG-PPO-Cell','Rolling-Joint':'Rolling-Heuristic'}
def run(tag,policy,seed0,count,gains=None,rho=None,rule='surplus',track=False):
    ss=[Cell(seed,tag,gains,track) for seed in range(seed0,seed0+count)]
    lat=np.zeros(count);active=ss.copy()
    while active:
        jobs=[(s,s.advance()) for s in active];jobs=[(s,o) for s,o in jobs if o is not None]
        if not jobs:break
        active=[s for s,o in jobs];orders=[o for s,o in jobs];B=active[0].B
        start=time.perf_counter();tleft=np.array([s.T-s.now for s in active])
        if policy in BASE:
            # Preserve published baseline dispatch. Remove deterministic
            # cutoff for stochastic durations, uniformly with the new policies.
            left=np.full(len(active),np.inf) if active[0].cv else tleft
            acts,ix=sim.cell_decisions(BASE[policy],orders,B,left)
        else:
            prices=np.array([s.price() for s in active]) if gains else np.broadcast_to(rho,(len(active),3))
            # Online price controller sees only past busy and queue lengths.
            # Order policy uses the nominal physical durations throughout.
            acts,ix=decide(policy,*pack(orders),B,tleft,prices,rule,stochastic=bool(active[0].cv))
        dur=(time.perf_counter()-start)/len(active)
        for (s,o),a,p in zip(jobs,acts,ix):
            o.priority=float(p);lat[s.seed-seed0]+=dur;s.act(o,int(a))
    rows=[]
    for s in ss:
        row=s.row();row['amortized_decision_ms']=1e3*lat[s.seed-seed0]/max(1,row['decisions']);rows.append(row)
    hist=np.stack([s.history/20 for s in ss]) if track else None
    return rows,hist

def save(path,rows):
    p=Path(path);p.parent.mkdir(exist_ok=True,parents=True)
    with p.with_suffix('.tmp').open('w') as out:
        w=csv.DictWriter(out,rows[0]);w.writeheader();w.writerows(rows)
    p.with_suffix('.tmp').replace(p)

