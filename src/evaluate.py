"""Paired physical evaluation. Random addresses are independent of the policy's call order."""
import os
import fcntl
import tempfile
import argparse, csv, hashlib, json, math, platform, sys, time
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import ndtri, stdtrit
from scipy.stats import binomtest, wilcoxon, rankdata
import torch
from core_model import Model
from elp_dp import configurations
from lg_ppo import Actor, SEEDS, budgets, greedy, scenario
from solvers import ACC,ABT,OBS,REJ,COM,Beliefs,describe,policy

BASE=("Immediate-Commit","Static Equal-Split","Precision-Balancing","Myopic-KG","Threshold-Screening","MASC")
ABL=("MASC w/o Mean-Conditioned Commit","MASC w/o Early Rejection","MASC w/o Paid Replacement")
MIS=("t3","t5","shift25","shift50","hetero")
METRICS=("J","D","reads","rejections","latency_ms")
EVAL_SEED=604129
RESULTS=Path("results")


def uniform(seed,episode,stage,candidate,read,channel):
    # A counter-based SplitMix64 finalizer on a fixed mixed-radix address.
    # Separate tuple fields support up to 2^20 episodes, 256 stages, 4096
    # candidates and 4096 reads. The run seed keys an independent stream.
    e=np.asarray(episode,dtype=np.uint64)
    u=lambda x:np.asarray(x,dtype=np.uint64)
    addr=(e<<u(35))|(u(stage)<<u(27))|(u(candidate)<<u(15))|(u(read)<<u(3))|u(channel)
    with np.errstate(over="ignore"):
        z=addr+u(seed)*u(0x9E3779B97F4A7C15)
        z=(z^(z>>u(30)))*u(0xBF58476D1CE4E5B9)
        z=(z^(z>>u(27)))*u(0x94D049BB133111EB)
        z=z^(z>>u(31))
    return ((z>>u(11)).astype(float)+.5)/2**53


def latent(c,seed,ids,r,j,mis):
    shift={"shift25":.25,"shift50":.5}.get(mis,0)
    return c.tau*(ndtri(uniform(seed,ids,r,j,0,0))+shift)


def measurement(c,seed,ids,r,j,n,x,mis):
    u=uniform(seed,ids,r,j,n,1)
    scale=c.sigma
    if mis=="hetero":scale=scale*(.7+.6*uniform(seed,ids,r,j,0,2))
    if mis in ("t3","t5"):
        nu=int(mis[1:])
        noise=stdtrit(nu,u)*math.sqrt((nu-2)/nu)
    else:noise=ndtri(u)
    return x+noise*scale


@lru_cache(maxsize=64)
def network(regime,variant,seed):
    net=Actor()
    modeldir=os.environ.get("SIIC_MODEL_FOLDER","round2_models")
    net.load_state_dict(torch.load(RESULTS/modeldir/f"{regime}_{variant}_{seed}.pt",weights_only=True,map_location="cpu"))
    return net.to(os.environ.get("SIIC_ACTOR_DEVICE","cpu")).eval()


class Lookup:
    def __init__(self,folder):
        self.folder=Path(folder)
        self.meta=json.loads((self.folder/"meta.json").read_text())
        self.x=np.asarray(self.meta["grid"])
        self.zero=np.full((1,),ABT+8*ABT,dtype=np.uint8)
    @lru_cache(maxsize=2000)
    def row(self,prefix,h,n):
        path=self.folder/(("_".join(map(str,prefix)) or "root")+".npz")
        if not path.is_file():return None
        key=f"h{h}_n{n}"
        with np.load(path) as z:return z[key] if key in z else None
    def action(self,s,d,objective):
        n=s.n.numpy();h=s.h.numpy();r=s.r.numpy()
        keys=np.column_stack([r,h,n,s.counts.numpy()])
        for i in range(s.model.M):keys[r<=i,i+3]=-1
        # Sort using the stage/count ledger only; frozen means select the state within each row.
        _,first,inv=np.unique(keys,axis=0,return_index=True,return_inverse=True)
        out=np.full(len(r),ABT,dtype=np.int64)
        idx=np.clip(np.rint((s.means.numpy()-self.x[0])/(self.x[1]-self.x[0])),0,len(self.x)-1).astype(int)
        curr=np.clip(np.rint((s.m.numpy()-self.x[0])/(self.x[1]-self.x[0])),0,len(self.x)-1).astype(int)
        for g,i in enumerate(first):
            select=np.flatnonzero(inv==g)
            row=self.row(tuple(keys[i,3:3+r[i]]),int(h[i]),int(n[i]))
            if row is None:continue
            grid=tuple(idx[select,j] for j in range(r[i]))+((curr[select] if n[i] else np.zeros(len(select),int)),)
            out[select]=(row[grid]//(1 if objective=="J" else 8))%8
        out=torch.from_numpy(out)
        bad=(out==ACC)&~d["accept"]
        out=torch.where(bad,torch.where(d["mask"][:,OBS],OBS,torch.where(d["mask"][:,REJ],REJ,ABT)),out)
        if objective=="J":out=torch.where(d["accept"],ACC,out)
        return out


def decision(name,s,d,lookup=None):
    if name.startswith("ELP-"):return lookup.action(s,d,name[-1])
    if name.startswith("PPO/"):
        _,regime,variant,seed=name.split("/")
        net=network(regime,variant,int(seed))
        device=next(net.parameters()).device
        inp={key:d[key].to(device) for key in ("features","mask","legal")}
        return greedy(net,inp,variant).cpu()
    return policy(name,s,d)


def episodes(c,B,name,N,seed,mis="",lookup=None,offset=0):
    s=Beliefs(c,B,N)
    ids=np.arange(offset,offset+N)
    j=np.zeros(N,dtype=int)
    latent_sum=np.zeros(N)
    legal=np.ones(N,dtype=bool)
    for ii,(mu,v,a) in enumerate(c.old):
        x=mu+math.sqrt(v)*ndtri(uniform(seed,ids,ii,0,0,3))
        latent_sum+=x;legal&=abs(x)<=a
    alive=np.ones(N,dtype=bool)
    stat=np.zeros((N,5))
    choices=np.zeros(N)
    elapsed=0.
    for _ in range(2*B+c.M+2):
        t=time.perf_counter()
        d=describe(s)
        act=decision(name,s,d,lookup).numpy()
        elapsed+=time.perf_counter()-t
        choices+=alive
        act[~alive]=ABT
        end=act==ACC
        if np.any(end & ~d["accept"].numpy()):raise AssertionError("unqualified acceptance")
        stage=s.r.numpy()
        x=latent(c,seed,ids,stage,j,mis)
        y=measurement(c,seed,ids,stage,j,s.n.numpy()+1,x,mis)
        con=(abs(x)<=s.ar.numpy()[stage])
        stat[:,0]+=end
        stat[:,1]+=end&legal&con&(abs(latent_sum+x)<=c.b)
        stat[:,2]+=act==OBS
        stat[:,3]+=act==REJ
        lock=act==COM
        latent_sum+=np.where(lock,x,0)
        legal&=~lock|con
        j=np.where(lock,0,j+(act==REJ))
        alive&=~((act==ACC)|(act==ABT))
        if not alive.any():break
        s.next(torch.from_numpy(act),y_obs=torch.from_numpy(y))
    else:raise AssertionError("finite horizon exceeded")
    stat[:,4]=1000*elapsed/max(choices.sum(),1)
    return stat,elapsed


def interval(x,binary=False):
    x=np.asarray(x)
    mean=x.mean()
    if binary:
        n=len(x);z=1.9599639845
        den=1+z*z/n
        mid=(mean+z*z/(2*n))/den
        half=z*math.sqrt(mean*(1-mean)/n+z*z/(4*n*n))/den
        return [float(mean),max(0,mid-half),min(1,mid+half)]
    half=1.9599639845*x.std(ddof=1)/np.sqrt(len(x)) if len(x)>1 else 0.
    return [float(mean),float(mean-half),float(mean+half)]


def paired(x,y):
    d=x-y
    nz=d[d!=0]
    w=int(np.sum(nz>0));l=len(nz)-w
    if not len(nz):return 1.,1.,w,l
    sign=binomtest(w,len(nz)).pvalue
    # For binary outcomes all non-zero absolute differences tie. The exact
    # two-sided randomization law for the signed-rank statistic is binomial.
    if np.all(abs(nz)==abs(nz[0])):wil=sign
    elif len(nz)<=30:
        ranks=np.rint(2*rankdata(abs(nz))).astype(int)
        ways=np.zeros(int(ranks.sum())+1,dtype=np.int64)
        ways[0]=1
        for rank in ranks:ways[rank:]+=ways[:-rank].copy()
        positive=int(ranks[nz>0].sum())
        wil=min(1.,2*min(ways[:positive+1].sum(),ways[positive:].sum())/(2**len(nz)))
    else:wil=float(wilcoxon(nz,method="approx").pvalue)
    return float(sign),float(wil),w,l


def experiment(key,c,B,n,names,seed,mis="",mapdir=None):
    folder=RESULTS/"paired"/key
    folder.mkdir(parents=True,exist_ok=True)
    fd=os.open(folder,os.O_RDONLY)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX)
        _experiment(key,c,B,n,names,seed,mis,mapdir)
    finally:
        os.close(fd)


def _experiment(key,c,B,n,names,seed,mis="",mapdir=None):
    folder=RESULTS/"paired"/key
    folder.mkdir(parents=True,exist_ok=True)
    lookup=Lookup(mapdir) if mapdir and any(n.startswith("ELP-") for n in names) else None
    for name in names:
        nick=name.replace("/","_")
        path=folder/(nick+".npz")
        version=("replacement-tree-r2-block" if name.startswith("MASC") else "ppo-r2" if name.startswith("PPO/") else "one-minimal-count" if name=="Immediate-Commit" else str(mapdir) if name.startswith("ELP-") else "original")
        effective=name.replace("PPO/2/",f"PPO/e1{key.split('_')[1]}/") if key.startswith("E1_") and name.startswith("PPO/2/") else name
        if path.exists():
            if version=="original":continue
            with np.load(path) as previous:
                if "policy_version" in previous and str(previous["policy_version"])==version:continue
        begin=time.perf_counter()
        raw,secs=episodes(c,B,effective,n,seed,mis,lookup)
        assert np.isfinite(raw).all() and np.all(raw[:,2]<=B)
        with tempfile.NamedTemporaryFile(dir=folder,prefix=nick+".",suffix=".tmp",delete=False) as f:
            tmp=Path(f.name)
            np.savez_compressed(f,raw=raw,policy_version=version,runtime=time.perf_counter()-begin,decision_seconds=secs)
        tmp.replace(path)
    meta=dict(bank_seed=seed,model=c.__dict__,B=B,N=n,misspecification=mis,mapdir=str(mapdir or ""),metrics=METRICS)
    design=folder/"design.json"
    if not lookup and design.exists():meta["mapdir"]=json.loads(design.read_text())["mapdir"]
    with tempfile.NamedTemporaryFile(dir=folder,mode="w",suffix=".tmp",delete=False) as f:
        json.dump(meta,f,allow_nan=False)
        tmp=Path(f.name)
    tmp.replace(design)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--part",choices=["E1","E2","E3"],required=True)
    p.add_argument("--models",action="store_true")
    p.add_argument("--analytical-only",action="store_true")
    p.add_argument("--only",default="")
    p.add_argument("--grids",default="161,61")
    a=p.parse_args()
    torch.set_num_threads(1)
    g2,g3=map(int,a.grids.split(","))
    def select(m,ablate=False,general=False):
        if not a.models:return list(BASE)+(list(ABL) if ablate else [])
        variants=["full","no-mask","no-mean","vanilla"] if ablate else ["full"]
        regimes=["general"] if general or ablate or m==12 else [str(m)]
        names=[f"PPO/{r}/{v}/{seed}" for r in regimes for v in variants for seed in SEEDS]
        return names
    if a.part=="E1":
        for lab,c0 in configurations().items():
            if a.only and a.only!=lab:continue
            for beta in [.75,.85,.9,.94,.96]:
                c=replace(c0,beta=beta)
                maps=RESULTS/os.getenv("SIIC_MAP_ROOT","maps_native")/f"{lab}_{beta:g}_30_{g2}"
                for B in [6,8,10,12,16,20,24,30]:
                    names=select(2)
                    if not a.models and not a.analytical_only:names+=["ELP-J","ELP-D"]
                    experiment(f"E1_{lab}_{beta:g}_{B}",c,B,2000,names,EVAL_SEED+11,mapdir=maps)
    if a.part=="E2":
        for m in (2,3,4,6,8,10):
            if a.only and str(m)!=a.only:continue
            c=scenario(m)
            maps={2:RESULTS/os.getenv("SIIC_MAP_ROOT","maps_native")/f"norm_0.85_30_{g2}",3:RESULTS/os.getenv("SIIC_MAP_ROOT","maps_native")/f"3_0.85_24_{g3}"}.get(m)
            for level,B in zip(["tight","moderate","slack"],budgets(c)):
                names=select(m)
                if maps and not a.models and not a.analytical_only:names+=["ELP-J","ELP-D"]
                experiment(f"E2_{m}_{level}",c,B,10000,names,EVAL_SEED+22,mapdir=maps)
    if a.part=="E3":
        c=scenario(4)
        if a.only in ("","ablation"):
            experiment("E3_ablation",c,budgets(c)[1],10000,select(4,ablate=True),EVAL_SEED+33)
        if a.only in ("","misspec"):
            for mis in MIS:
                experiment(f"E3_{mis}",c,budgets(c)[1],10000,select(4,general=True),EVAL_SEED+44,mis)
        if a.only in ("","zero"):
            for m in [6,8,10,12]:
                c=scenario(m)
                experiment(f"E3_zero_{m}",c,budgets(c)[1]+1,10000,select(m,general=True),EVAL_SEED+55)
if __name__=="__main__":main()
