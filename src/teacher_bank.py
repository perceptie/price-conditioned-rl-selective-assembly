"""Training-only state/action demonstrations. Banks use no evaluation trajectories."""
import argparse,os,time
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from core_model import Model
from elp_dp import configurations
from solvers import Beliefs,describe,policy,ABT,ACC
from lg_ppo import scenario,budgets

def regimes(name):
    if name.startswith('e1'):
        c=configurations()[name[2:]]
        return [(replace(c,beta=beta),B) for beta in (.75,.85,.9,.94,.96) for B in (6,8,10,12,16,20,24,30)]
    if name=='cell':
        c=Model(M=4,a=.2,b=.15,tau=.1,sigma=.05,beta=.85)
        return [(c,B) for B in (6,8,12,16)]
    if name=='10slack':return [(scenario(10),40)]
    if name=='general':
        # Vary per-slot risk and variance margins on small training assemblies.
        # Every draw still has precisely 2, 3 or 4 components.
        return [(replace(scenario(m),b=scenario(m).b*scale,beta=beta),B)
                for m in (2,3,4) for scale,beta in ((1,.85),(.85,.90),(1.15,.80))
                for B in budgets(scenario(m))]
    ms=(int(name),)
    return [(scenario(m),B) for m in ms for B in budgets(scenario(m))]

def bank(name,root):
    path=root/(name+'.npz')
    if path.exists():return
    configs=regimes(name)
    rng=np.random.default_rng(55397+sum(map(ord,name)))
    n=160 if len(configs)>12 else 384
    xs=[];ys=[];masks=[]
    for c,B in configs:
        s=Beliefs(c,B,n);alive=torch.ones(n,dtype=torch.bool)
        for _ in range(2*B+c.M+2):
            d=describe(s);a=policy('MASC',s,d)
            xs.append(d['features'][alive].numpy());ys.append(a[alive].numpy());masks.append(d['mask'][alive].numpy())
            # Expose the oracle to off-policy but physically attainable states.
            noisy=torch.from_numpy(rng.random(n)<.07)
            perturb=torch.from_numpy(rng.random((n,5))).masked_fill(~d['mask'],-1).argmax(1)
            a=torch.where(noisy,perturb,a)
            a=torch.where(alive,a,ABT);alive=alive&(a!=ACC)&(a!=ABT)
            if not alive.any():break
            s.next(a,innovation=torch.from_numpy(rng.normal(size=n)))
        else:raise RuntimeError('teacher path exceeded horizon')
    np.savez_compressed(path,x=np.concatenate(xs),a=np.concatenate(ys),mask=np.concatenate(masks),seed=55397+sum(map(ord,name)))
    print(name,len(np.concatenate(ys)),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    p=argparse.ArgumentParser();p.add_argument('regimes',nargs='+');a=p.parse_args()
    root=Path('results/teacher_banks');root.mkdir(exist_ok=True)
    for name in a.regimes:bank(name,root)

