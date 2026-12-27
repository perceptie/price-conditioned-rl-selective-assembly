"""Causal event-driven voltage inspection/assembly surrogate, in simulation seconds."""
from collections import deque,Counter
import argparse, csv, heapq, json, math, time
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import torch
from core_model import Model, mass
from evaluate import decision,uniform,latent,measurement,network
from lg_ppo import SEEDS
from solvers import Beliefs, describe, probability, OBS,COM,REJ,ACC,ABT,ACTIONS

CELL=Model(M=4,a=.20,b=.15,tau=.10,sigma=.05,beta=.85)
# horizon, mean Poisson interarrival, read budget per order, parallel trays
CONFIGS={"light8":(480.,35.,8,2),"light16":(480.,35.,16,2),
         "busy8":(480.,12.,8,3),"busy16":(480.,12.,16,3)}
NAMES=["FIFO-Fixed","Static-Split","Precision-Balancing","Myopic-KG","Rolling-Heuristic","MASC-Cell","LG-PPO-Cell"]
POLICY={"Static-Split":"Static Equal-Split","Myopic-KG":"Myopic-KG"}
DURATION={"read":1.2,"place":2.5,"recycle":1.5,"finish":4.0}
RESOURCE={"read":"inspection","place":"transfer","recycle":"transfer","finish":"weld"}


@dataclass
class Order:
    key:int
    created:float
    tray:int
    h:int
    n:int=0
    m:float=0.
    r:int=0
    j:int=0
    locked:list=field(default_factory=list)
    truth:list=field(default_factory=list)
    touched:bool=False
    waiting:str=""
    priority:float=0.
    fixed_mean:float=0.
    fixed_variance:float=0.
    fixed_product:float=1.
    sum_fail:float=0.

    def __post_init__(self):
        for m,n in self.locked:self.add_fixed(m,n)

    def add_fixed(self,m,n):
        v=CELL.v(n)
        p=float(mass(m,v,CELL.a))
        self.fixed_mean+=m/CELL.tau
        self.fixed_variance+=v/CELL.tau**2
        self.fixed_product*=p
        self.sum_fail+=1-p


class Shift:
    def __init__(self,seed,cfg,trace=False,arrival_override=None):
        self.seed=seed
        self.T,self.gap,self.B,self.trays=cfg
        self.timeline=[] if trace else None
        self.queue=[]
        self.seq=0;self.now=0.
        self.available=deque(range(self.trays))
        self.backlog=deque()
        self.orders={}
        self.resources={r:deque() for r in RESOURCE.values()}
        self.busy={r:None for r in self.resources}
        self.util={r:0. for r in self.resources}
        self.num=Counter()
        self.arrival_override=arrival_override
        self.cycle=0.
        self.schedule(0.,"arrival",0)

    def log(self,kind,order,**fields):
        if self.timeline is not None:self.timeline.append(dict(time=self.now,event=kind,order=order,**fields))

    def schedule(self,t,kind,order,payload=None):
        if t<self.now:raise RuntimeError("retroactive event")
        self.seq+=1
        heapq.heappush(self.queue,(t,self.seq,kind,order,payload))

    def fill(self):
        while self.backlog and self.available:
            key,t=self.backlog.popleft()
            assert t<=self.now
            o=Order(key,t,self.available.popleft(),self.B)
            self.orders[key]=o
            self.log("admit",key,tray=o.tray)
            self.schedule(self.now,"decide",key)

    def request(self,o,job):
        res=RESOURCE[job]
        assert not o.waiting
        o.waiting=job
        self.resources[res].append((o.key,job,self.now))
        self.start(res)

    def start(self,res):
        if self.busy[res] or not self.resources[res]:return
        queue=self.resources[res]
        pos=max(range(len(queue)),key=lambda j:self.orders[queue[j][0]].priority)
        key,job,created=queue[pos]
        del queue[pos]
        assert created<=self.now
        end=self.now+DURATION[job]
        self.busy[res]=(key,job)
        self.util[res]+=min(self.T,end)-self.now
        self.log("start",key,resource=res,operation=job,requested=created,tray=self.orders[key].tray,dispatch_priority=self.orders[key].priority)
        self.schedule(end,"complete",key,job)

    def release(self,o):
        self.available.append(o.tray)
        del self.orders[o.key]
        self.fill()

    def complete(self,o,job):
        res=RESOURCE[job]
        assert self.busy[res]==(o.key,job) and o.waiting==job
        self.busy[res]=None;o.waiting=""
        self.log("end",o.key,resource=res,operation=job,tray=o.tray)
        self.start(res)
        self.finish_operation(o,job)

    def observed_reading(self,o,x):
        return float(measurement(CELL,self.seed,o.key,o.r,o.j,o.n+1,x,""))

    def finish_operation(self,o,job):
        if job=="finish":
            assert len(o.truth)==CELL.M
            valid=max(map(abs,o.truth))<=CELL.a and abs(sum(o.truth))<=CELL.b
            self.num["qualified"]+=int(valid);self.num["delivered"]+=1
            self.cycle+=self.now-o.created
            self.log("delivery",o.key,qualified=bool(valid),cycle_time=self.now-o.created)
            self.release(o)
            return
        if job=="recycle":
            self.num["scrap"]+=1
            o.n=0;o.m=0.;o.j+=1;o.touched=False
        else:
            x=float(latent(CELL,self.seed,o.key,o.r,o.j,""))
            if job=="read":
                assert o.h>=1
                y=self.observed_reading(o,x)
                o.m+=(y-o.m)/(o.n+1+(CELL.sigma/CELL.tau)**2)
                o.n+=1;o.h-=1
                self.log("reading",o.key,stage=o.r,candidate=o.j,read=o.n,value=y)
            else:
                o.add_fixed(o.m,o.n)
                o.locked.append((o.m,o.n));o.truth.append(x)
                self.log("lock",o.key,stage=o.r,candidate=o.j)
                o.r+=1;o.m=0.;o.n=0;o.j=0;o.touched=False
                if o.r==CELL.M:
                    self.request(o,"finish")
                    return
        self.schedule(self.now,"decide",o.key)

    def advance(self):
        while self.queue and self.queue[0][0]<=self.T:
            self.now,_,kind,key,payload=heapq.heappop(self.queue)
            if kind=="arrival":
                self.num["arrived"]+=1
                self.log("arrival",key)
                self.backlog.append((key,self.now));self.fill()
                if self.arrival_override is None:
                    dt=-self.gap*math.log(float(uniform(self.seed,key,0,0,0,4)))
                    self.schedule(self.now+dt,"arrival",key+1)
                elif key<len(self.arrival_override):
                    self.schedule(self.arrival_override[key],"arrival",key+1)
            elif kind=="complete":self.complete(self.orders[key],payload)
            else:
                o=self.orders[key]
                assert o.created<=self.now and not o.waiting
                return o
        return None

    def act(self,o,a):
        self.log("decision",o.key,action=ACTIONS[a],stage=o.r,n=o.n,posterior_mean=o.m,h=o.h,tray=o.tray,dispatch_priority=o.priority,remaining_shift=self.T-self.now)
        self.num["decisions"]+=1
        if a==ABT:
            self.num["aborted"]+=1
            self.num["scrap"]+=o.r+int(o.touched)
            self.release(o)
            return
        if not o.touched:self.num["acquired"]+=1;o.touched=True
        if a==OBS and o.h<1:raise AssertionError("unpaid read")
        if a==REJ and not o.n:raise AssertionError("empty reject")
        if a==ACC and o.r!=3:raise AssertionError("incomplete acceptance")
        if a==COM and o.r==3:raise AssertionError("illegal final lock")
        self.request(o,{OBS:"read",COM:"place",ACC:"place",REJ:"recycle"}[a])

    def row(self):
        n=self.num
        assert n["arrived"]==n["aborted"]+n["delivered"]+len(self.orders)+len(self.backlog)
        return dict(seed=self.seed,arrived=n["arrived"],delivered=n["delivered"],qualified=n["qualified"],
                    aborted=n["aborted"],in_flight=len(self.orders),backlog=len(self.backlog),acquired=n["acquired"],
                    scrapped=n["scrap"],delivered_cycle_sum=self.cycle,decisions=n["decisions"],
                    **{r+"_util":v/self.T for r,v in self.util.items()})


def view(orders,B):
    s=Beliefs(CELL,B,len(orders))
    counts=np.zeros((len(orders),4),int)
    means=np.zeros((len(orders),4))
    for i,o in enumerate(orders):
        for j,(m,n) in enumerate(o.locked):means[i,j],counts[i,j]=m,n
    s.means=torch.from_numpy(means);s.counts=torch.from_numpy(counts)
    for key in ("r","h","n","m"):setattr(s,key,torch.as_tensor([getattr(o,key) for o in orders],dtype=getattr(s,key).dtype))
    fixed=np.arange(4)<s.r.numpy()[:,None]
    vv=CELL.v(counts)
    s.sm=s.means.sum(1)
    s.sv=torch.from_numpy((vv*fixed).sum(1))
    s.p=torch.from_numpy(np.where(fixed,mass(means,vv,.2),1).prod(1))
    return s


def cell_decisions(name,orders,B,tleft,seed=None):
    """Policy input contains only locked beliefs, current observations and a public clock."""
    from fast_belief import arrays,resolve
    from masc_value import score_array,accept_payoff
    count=len(orders);M=CELL.M
    z=np.zeros((count,8));mm=np.zeros((count,M));nn=np.zeros((count,M))
    for i,o in enumerate(orders):
        z[i,:4]=o.r,o.h,o.n,o.m/CELL.tau
        z[i,4:8]=o.fixed_mean,o.fixed_variance,o.fixed_product,o.sum_fail
        if o.r==M-1:
            for j,(locked_m,locked_n) in enumerate(o.locked):mm[i,j]=locked_m/CELL.tau;nn[i,j]=locked_n
    x,mask,unc,d=arrays(CELL,B,z);ix=np.flatnonzero(unc)
    if len(ix):
        mus=mm[ix].copy();ns=nn[ix].copy();mus[:,-1]=z[ix,3];ns[:,-1]=z[ix,2]
        mask[ix,3]=resolve(CELL,mus,ns);x[ix,18]=mask[ix,3]
    k,n,h=d[:,0],d[:,1],d[:,2]
    minimum=np.maximum(0,d[:,6]-n)
    base=DURATION['place']*k+DURATION['finish']
    lower=base+DURATION['read']*minimum
    # Reads already spent remain sunk. Each new slot still needs its first
    # measurement in this cell; continuation estimates use only visible budgets.
    service=base+DURATION['read']*np.maximum(minimum,k-1+(n==0))
    if name=='MASC-Cell':
        states=z[:,[4,5,6,3,2,0,1]].copy(order='C')
        acts,q=score_array(CELL,states,mask)
        accept_payoff(CELL,states,mask,acts,q,mm,nn,all_values=True)
        durations=np.stack((base+1.2*(1+np.maximum(k-1,np.maximum(0,minimum-1))),
                           base+1.2*np.maximum(k-1,d[:,7]),base+1.5+1.2*np.maximum(k,d[:,6]),
                           base,np.ones(count)),1)
        rate=q/durations
        acts=rate.argmax(axis=1)
        priority=rate[np.arange(count),acts]
    elif name=='LG-PPO-Cell':
        votes=[];critics=[]
        for modelseed in (SEEDS if seed is None else [seed]):
            net=network('cell','full',modelseed)
            dev=next(net.parameters()).device
            with torch.inference_mode():
                logits,critic=net(torch.from_numpy(x).to(dev))
            votes.append(logits.cpu().numpy());critics.append(critic.cpu().numpy())
        acts=np.where(mask,np.mean(votes,axis=0),-1e9).argmax(1)
        priority=np.clip(np.mean(critics,axis=0),0,1)/service
    elif name=='Rolling-Heuristic':
        target=np.floor((n+h)/k)
        reject=(n>=1)&(h>=k)&(d[:,5]<CELL.beta**(1/k))
        acts=np.where(mask[:,3],ACC,np.where(reject,REJ,np.where(n<target,OBS,np.where(k>1,COM,ABT))))
        priority=1/(base+1.2*(np.maximum(0,target-n)+(k-1)*target))
    else:
        state=view(orders,B)
        acts=decision(POLICY.get(name,name),state,describe(state)).numpy()
        priority=np.zeros(count)
    if name in ('LG-PPO-Cell','MASC-Cell'):
        impossible=lower>np.asarray(tleft)+1e-12
        acts=np.where(impossible,ABT,acts);priority=np.where(impossible,0.,priority)
    return acts,priority


def simulate(name,shifts,model_seed=None):
    active=shifts[:]
    latency={s.seed:0. for s in shifts}
    while active:
        jobs=[(shift,shift.advance()) for shift in active]
        jobs=[(s,o) for s,o in jobs if o is not None]
        if not jobs:break
        active=[s for s,o in jobs]
        orders=[o for s,o in jobs]
        start=time.perf_counter()
        acts,priority=cell_decisions(name,orders,active[0].B,[s.T-s.now for s in active],model_seed)
        for o,index in zip(orders,priority.tolist()):o.priority=index
        dt=(time.perf_counter()-start)/len(active)
        for (s,o),a in zip(jobs,acts):
            if hasattr(s,"latency_ns"):s.latency_ns.append(dt*1e9)
            latency[s.seed]+=dt
            s.act(o,a)
    rows=[]
    for s in shifts:
        row=s.row()
        row["amortized_decision_ms"]=1000*latency[s.seed]/max(1,row["decisions"])
        rows.append(row)
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--models",action="store_true")
    p.add_argument("--seed-model",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(exist_ok=True,parents=True)
    for label,cfg in CONFIGS.items():
        for name in (NAMES[-1:] if a.models else NAMES[:-1]):
            file=a.out/f"{label}_{name}.csv"
            revision="round2_block" if name=="MASC-Cell" else "round2_final"
            receipt=a.out/f"{label}_{name}_{revision}.done"
            if file.exists() and receipt.exists():continue
            shifts=[Shift(729100+i,cfg,trace=(i==0 and label=="busy16")) for i in range(200)]
            rows=simulate(name,shifts,a.seed_model)
            pending=file.with_suffix(".tmp")
            with pending.open("w") as stream:
                w=csv.DictWriter(stream,rows[0]);w.writeheader();w.writerows(rows)
            pending.replace(file)
            if shifts[0].timeline is not None:
                trace=a.out/f"gantt_{name}.json"
                payload={"seed":shifts[0].seed,"horizon":cfg[0],"policy":name,"events":shifts[0].timeline}
                if name=="LG-PPO-Cell":
                    payload.update(checkpoint_regime="cell",training_seeds=list(SEEDS) if a.seed_model is None else [a.seed_model])
                tmp=trace.with_suffix(".tmp");tmp.write_text(json.dumps(payload,allow_nan=False));tmp.replace(trace)
            receipt.write_text("complete")
            print(label,name,sum(r["qualified"] for r in rows)/200,flush=True)
if __name__=="__main__":main()
