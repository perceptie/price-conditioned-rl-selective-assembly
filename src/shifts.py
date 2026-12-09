import sys, os, time, csv, argparse
from pathlib import Path
import numpy as np
import torch
import ariac_cell_sim as sim
from ariac_cell_sim import CELL, DURATION, RESOURCE
import evaluate

CONFIGS=dict(sim.CONFIGS,busy32=(480.,12.,32,3),busy_inf=(480.,12.,64,3),overload16=(480.,8.,16,3))

class Shift(sim.Shift):
    def complete(self,o,job):
        if job=='read':self.num['read_done']+=1
        return super().complete(o,job)
    def row(self):
        z=super().row()
        return dict(z,reads=self.num['read_done'],admitted=z['arrived']-z['backlog'])

# Execute the original counter RNG functions in vector blocks; table entries are
# addressed by the identical (shift,key,stage,candidate,read) indices.
def rng_tables(seed0,count,B,orderlimit=100,jlimit=4):
    keys=np.arange(orderlimit)[:,None,None,None]
    r=np.arange(4)[None,:,None,None];j=np.arange(jlimit)[None,None,:,None]
    n=np.arange(1,min(B,16)+1)[None,None,None,:]
    cache={}
    ucache={}
    for seed in range(seed0,seed0+count):
        xx=evaluate.latent(CELL,seed,keys,r,j,'')
        yy=evaluate.measurement(CELL,seed,keys,r,j,n,xx,'')
        cache[seed]=(xx[...,0],yy)
        ucache[seed]=evaluate.uniform(seed,np.arange(orderlimit),0,0,0,4)
    sim.latent=lambda c,seed,k,r,j,mis: cache[seed][0][k,r,j] if seed in cache and k<orderlimit and j<jlimit else evaluate.latent(c,seed,k,r,j,mis)
    sim.measurement=lambda c,seed,k,r,j,n,x,mis:cache[seed][1][k,r,j,n-1] if seed in cache and k<orderlimit and j<jlimit and n<=min(B,16) else evaluate.measurement(c,seed,k,r,j,n,x,mis)
    sim.uniform=lambda seed,k,r,j,n,ch:ucache[seed][k] if seed in ucache and k<orderlimit and (r,j,n,ch)==(0,0,0,4) else evaluate.uniform(seed,k,r,j,n,ch)
    return cache

def run(policy,tag,seed0,count,out,scale=1,priority='rate'):
    cfg=CONFIGS[tag]; t=time.monotonic()
    path=Path(out)/f'{policy}_{tag}_{seed0}_{count}_{scale:g}_{priority}.csv'
    if path.exists():return
    path.parent.mkdir(exist_ok=True)
    rng_tables(seed0,count,cfg[2])
    ss=[Shift(seed0+i,cfg) for i in range(count)]
    if policy in ('MASC-Cell','LG-PPO-Cell'):
        rows=sim.simulate(policy,ss)
    else:
        import sp_control
        rows=sp_control.simulate(policy,ss,tag,scale,priority)
    for row in rows: row.update(policy=policy,config=tag,scale=scale,priority=priority)
    with path.with_suffix('.tmp').open('w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    path.with_suffix('.tmp').replace(path)
    print(path, np.mean([z['qualified'] for z in rows]), round(time.monotonic()-t,2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--policy',nargs='+',required=True);p.add_argument('--cfg',nargs='+',default=list(CONFIGS))
    p.add_argument('--seed',type=int,default=729100);p.add_argument('--count',type=int,default=200)
    p.add_argument('--out',default='shifts');p.add_argument('--scale',type=float,default=1)
    p.add_argument('--priority',default='rate');a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    for tag in a.cfg:
        for name in a.policy:run(name,tag,a.seed,a.count,a.out,a.scale,a.priority)

