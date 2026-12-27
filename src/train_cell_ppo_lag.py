"""On-policy full-shift PPO with two measured occupancy constraints."""
import argparse, csv, hashlib, json, multiprocessing as mp, os, resource, time
from pathlib import Path
import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from cell_jims import Cell
from lg_ppo import Actor
from policy_registry import ledger,remaining
from train_price import SEEDS

class ShiftActor(Actor):
    def __init__(self):
        super().__init__()
        self.body[0]=nn.Linear(35,128)
        self.cost=nn.Linear(128,2)
    def forward(self,x):
        h=self.body(x)
        return self.actor(h),torch.cat((self.critic(h),self.cost(h)),1)
    def warm(self,path):
        state=torch.load(path,map_location='cpu',weights_only=True)
        state['body.0.weight']=F.pad(state['body.0.weight'],(0,7))
        state['cost.weight']=torch.zeros_like(self.cost.weight);state['cost.bias']=torch.zeros_like(self.cost.bias)
        self.load_state_dict(state)

def collect(payload):
    state,specs=payload
    torch.set_num_threads(1)
    net=ShiftActor();net.load_state_dict(state);net.eval()
    cells=[];streams=[];rows=[];after=[]
    for ident,B,gap in specs:
        cells.append(Cell(ident,'training',gains=None,cfg=(480.,gap,B,3)))
        streams.append(np.random.default_rng(np.random.SeedSequence([ident,4103])))
        rows.append([]);after.append([])
    active=list(range(len(specs)))
    with torch.inference_mode():
        while active:
            groups={}
            for i in active:
                s=cells[i];o=s.advance()
                if rows[i]:
                    previous=after[i];now=(s.num['qualified'],*s.actual_busy[:2]/480.)
                    rows[i][-1].append(np.subtract(now,previous))
                if o is not None:groups.setdefault(s.B,[]).append((i,o))
            active=[]
            for B,items in groups.items():
                ids,orders=zip(*items);batch=[cells[i] for i in ids];active.extend(ids)
                _,_,_,ledger_x,mask,d=ledger(orders,B)
                x=np.ascontiguousarray(np.column_stack((ledger_x,[s.public_state() for s in batch])),dtype=np.float32)
                left=np.array([s.T-s.now for s in batch])
                impossible=2.5*d[:,0]+4+1.2*np.maximum(0,d[:,6]-d[:,1])>left+1e-12
                mask[impossible,:4]=False
                logits,values=net(torch.from_numpy(x));logs=logits.masked_fill(~torch.from_numpy(mask),-1e9).log_softmax(1).numpy()
                probs=np.exp(logs);values=values.numpy()
                acts=np.array([streams[i].choice(5,p=p.astype(float)/p.sum(dtype=float)) for i,p in zip(ids,probs)])
                denom=remaining(d,acts).max(1)
                for j,(i,o) in enumerate(items):
                    s=cells[i];a=acts[j];o.priority=0. if a==4 else max(0.,float(values[j,0]))/denom[j]
                    rows[i].append([x[j].copy(),mask[j].copy(),a,logs[j,a],values[j].copy()])
                    after[i]=(s.num['qualified'],*s.actual_busy[:2]/480.);s.act(o,int(a))
    trajectories=[]
    for s,rollout in zip(cells,rows):
        fields=tuple(map(np.asarray,zip(*rollout)))
        total=fields[-1].sum(0)
        np.testing.assert_allclose(total,[s.num['qualified'],s.util['inspection']/480,s.util['transfer']/480],atol=1e-10,rtol=0)
        trajectories.append((s.seed,fields))
    return trajectories,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

def update(net,opt,episodes,lambdas,limit=None):
    fields=[];costs=[]
    for _,(x,mask,a,lp,v,r) in episodes:
        adv=np.zeros_like(v);g=np.zeros(3);next_v=np.zeros(3)
        for i in reversed(range(len(r))):
            g=r[i]+next_v-v[i]+.97*g;adv[i]=g;next_v=v[i]
        costs.append(r[:,1:].sum(0))
        fields.append((x,mask,a,lp,adv,v+adv))
    X,K,A,L,adv,R=(torch.from_numpy(np.concatenate(c)) for c in zip(*fields))
    X,K,A,L,adv,R=(v[:limit] for v in (X,K,A,L,adv,R))
    g=adv[:,0]-adv[:,1:]@torch.tensor(lambdas,dtype=adv.dtype)
    g=(g-g.mean())/(g.std(unbiased=False)+1e-7)
    for _ in range(2):
        for ids in torch.randperm(len(A)).split(1536):
            logits,v=net(X[ids]);log=logits.masked_fill(~K[ids],-1e9).log_softmax(1)
            ratio=(log.gather(1,A[ids,None])[:,0]-L[ids]).exp()
            loss=-torch.minimum(ratio*g[ids],ratio.clamp(.8,1.2)*g[ids]).mean()+.5*(v-R[ids]).square().mean()+.005*(log.exp()*log).sum(1).mean()
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),.5);opt.step()
    return np.maximum(0,lambdas+.05*(np.mean(costs,axis=0)-[.85,.98]))

def train(seed,warm,out,shifts_per_update,updates,workers=None,collector_only=False,smoke=False,target_decisions=None):
    torch.set_num_threads(1);torch.manual_seed(seed)
    net=ShiftActor();net.warm(warm)
    opt=torch.optim.Adam(net.parameters(),lr=.00012)
    rng=np.random.default_rng(np.random.SeedSequence([seed,4101]))
    available=psutil.virtual_memory().available
    max_workers=max(1,min(len(os.sched_getaffinity(0)),int((available-8*2**30)/(.7*2**30)),shifts_per_update))
    workers=min(workers,max_workers) if workers else max_workers
    lambdas=np.zeros(2);rows=[];total=0;peak=0;out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();optimized=0
    with mp.get_context('fork').Pool(workers) as pool:
        u=0
        while (u<updates if target_decisions is None else optimized<target_decisions):
            specs=[]
            n_shifts=shifts_per_update
            if target_decisions and total:
                per_shift=total/sum(r["shifts"] for r in rows)
                n_shifts=min(shifts_per_update,max(1,int(np.ceil((target_decisions-optimized)/per_shift))))
            for k in range(n_shifts):
                ident=int(rng.integers(2**32,2**53))
                # Development-only shifts reuse S with scenario variation in timing runs.
                if smoke:ident=1000000+(u*shifts_per_update+k)%20
                specs.append((ident,int(rng.choice([12,24])),float(rng.uniform(14,30))))
            chunks=[specs[i::workers] for i in range(min(workers,len(specs)))]
            state={k:v.detach().clone() for k,v in net.state_dict().items()}
            before=time.monotonic()
            batches=pool.map(collect,[(state,c) for c in chunks])
            seconds=time.monotonic()-before
            iters=[iter(batch) for batch,_ in batches]
            episodes=[next(iters[i%len(iters)]) for i in range(len(specs))];n=sum(len(e[1][0]) for e in episodes)
            peak=max(peak,max(rss for _,rss in batches));total+=n
            used=n if target_decisions is None else min(n,target_decisions-optimized)
            if not collector_only:lambdas=update(net,opt,episodes,lambdas,used)
            optimized+=used
            u+=1
            rows.append(dict(update=u,optimized_decisions=used,shifts=len(episodes),decisions=n,collect_s=seconds,shifts_s=len(episodes)/seconds,
                             decisions_s=n/seconds,lambda_I=lambdas[0],lambda_T=lambdas[1],shift_specs=[dict(seed=ident,B=B,gap=gap) for ident,B,gap in specs]))
    elapsed=time.monotonic()-start
    if not collector_only:torch.save(net.state_dict(),out/f'lag_{seed}.pt')
    record=dict(seed=seed,warm_sha256=hashlib.sha256(warm.read_bytes()).hexdigest(),workers=workers,updates=len(rows),optimized_decisions=optimized if not collector_only else 0,
                collector_only=collector_only,smoke=smoke,shifts=sum(r["shifts"] for r in rows),transitions=total,seconds=elapsed,
                shifts_s=sum(r["shifts"] for r in rows)/elapsed,decisions_s=total/elapsed,worker_peak_rss_kib=peak,
                parent_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,device='cpu',vram_allocated_bytes=0,history=rows)
    (out/f'collector_{seed}.json').write_text(json.dumps(record,indent=2))
    return record
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    p.add_argument('--warm-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int);p.add_argument('--shifts-per-update',type=int,required=True)
    budget=p.add_mutually_exclusive_group(required=True);budget.add_argument('--updates',type=int);budget.add_argument('--target-decisions',type=int);p.add_argument('--collector-only',action='store_true');p.add_argument('--smoke',action='store_true')
    a=p.parse_args();train(a.seed,a.warm_dir/f'cell_full_{a.seed}.pt',a.out,a.shifts_per_update,a.updates,a.workers,a.collector_only,a.smoke,a.target_decisions)
