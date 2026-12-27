"""On-policy GPU PPO for realized conformance, with a finite training-only BC warm start."""
import argparse,csv,json,math,os,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from core_model import Model,frontier
from solvers import FEATURES

SEEDS=(1381,2731,4621)
VARIANTS=('full','no-mask','no-mean','vanilla')
REGIMES=('2','10','general','cell','e1norm','e1cell2','e1cell4','3','4','6','8')

def scenario(m):return Model(M=m,b=math.sqrt(m/2))
def budgets(c):
    base=max(c.M,int(frontier(c.M,c.oldv,1,c)));return [base,base+c.M,base+3*c.M]

class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(FEATURES,128),nn.LayerNorm(128),nn.Tanh(),
                                nn.Linear(128,128),nn.LayerNorm(128),nn.Tanh())
        self.actor=nn.Linear(128,5);self.critic=nn.Linear(128,1)
        nn.init.orthogonal_(self.actor.weight,.01);nn.init.zeros_(self.actor.bias)
        # Same initialization for all variants: order abandonment is initially uncommon.
        with torch.no_grad():self.actor.bias[3]=1.;self.actor.bias[4]=-2.
    def forward(self,x):
        y=self.body(x);return self.actor(y),self.critic(y)[:,0]

def inputs(d,variant):
    x=d['features']
    if variant in ('no-mean','vanilla'):
        x=x.clone();x[:,[6,7,9,13,19,20,23,24,25]]=0
    return x,(d['legal'] if variant in ('no-mask','vanilla') else d['mask'])

def greedy(net,d,variant):
    x,mask=inputs(d,variant)
    with torch.no_grad():logits,_=net(x)
    return logits.masked_fill(~mask,-1e9).argmax(1)

def bc_weight(update,updates,variant):
    if variant=='vanilla' or update>=updates//4:return 0.
    return max(0.,1-update/(updates//4)) if update>=16 else 1.

def train(root,regime,variant,seed,updates,size,horizon,limit=None):
    from teacher_bank import regimes
    from fast_belief import CudaPopulation
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    long_regime=regime in ('6','8','10','10slack')
    if long_regime:horizon=max(horizon,32)
    if regime=='general':horizon=max(horizon,16)
    rng=np.random.default_rng(seed);configs=regimes(regime)
    net=Actor().cuda();optim=torch.optim.Adam(net.parameters(),lr=.00045,fused=True)
    if variant!='vanilla':
        with np.load(Path('results/teacher_banks')/(regime+'.npz')) as f:
            demos=torch.as_tensor(f['x'],device='cuda');labels=torch.as_tensor(f['a'],device='cuda')
            demo_mask=torch.as_tensor(f['mask'],device='cuda')
        if variant=='no-mean':
            demos=demos.clone();demos[:,[6,7,9,13,19,20,23,24,25]]=0
    envs={};rows=[];steps=0;start=time.perf_counter()
    stem=f'{regime}_{variant}_{seed}'
    curve=root/(stem+'.progress.csv')
    # Balanced random cycles ensure every design appears in each complete pass.
    order=[]
    for u in range(updates if limit is None else min(limit,updates)):
        if not order:order=rng.permutation(len(configs)).tolist()
        idx=order.pop();c,B=configs[idx]
        if idx not in envs:envs[idx]=CudaPopulation(c,B,size)
        e=envs[idx]
        xs=[];ks=[];actions=[];lp=[];values=[];rewards=[];dones=[]
        noise=torch.randn(horizon,size,5,device='cuda')
        gumbels=-torch.empty(horizon,size,5,device='cuda').exponential_().log()
        with torch.no_grad():
            for t in range(horizon):
                d=e.features();x,mask=inputs(d,variant)
                logits,val=net(x);logits=logits.masked_fill(~mask,-1e9)
                a=(logits+gumbels[t]).argmax(1)
                xs.append(x.clone());ks.append(mask.clone());actions.append(a);values.append(val)
                lp.append(F.log_softmax(logits,1).gather(1,a[:,None])[:,0])
                rewards.append(e.step(a,noise[t]));dones.append(a>=3)
            endx,_=inputs(e.features(),variant);_,vn=net(endx)
            G=[];g=torch.zeros_like(vn)
            for t in reversed(range(horizon)):
                keep=~dones[t];delta=rewards[t]+keep*vn-values[t]
                if long_regime:delta=(actions[t]==3).float()+keep*vn-values[t]
                g=delta+(.995 if long_regime else .97)*keep*g;G.append(g);vn=values[t]
            G=torch.cat(G[::-1]);R=G+torch.cat(values);G=(G-G.mean())/(G.std(unbiased=False)+1e-7)
            X=torch.cat(xs);K=torch.cat(ks);A=torch.cat(actions);L=torch.cat(lp)
        weight=bc_weight(u,updates,variant)
        optim.param_groups[0]['lr']=.00006+.00039*(1+math.cos(math.pi*u/updates))/2
        batch=4096 if horizon>=16 else 2048
        for _ in range(2):
            for ix in torch.randperm(len(X),device='cuda').split(batch):
                logits,pred=net(X[ix]);logs=F.log_softmax(logits.masked_fill(~K[ix],-1e9),1)
                ratio=(logs.gather(1,A[ix,None])[:,0]-L[ix]).exp()
                obj=torch.minimum(ratio*G[ix],ratio.clamp(.8,1.2)*G[ix]).mean()
                entropy=-(logs*logs.exp()).sum(1).mean()
                loss=-obj+.5*F.mse_loss(pred,R[ix])-(.009-.007*u/updates)*entropy
                if weight:
                    j=torch.randint(len(demos),(1024,),device='cuda')
                    bc,_=net(demos[j])
                    if variant not in ('no-mask','vanilla'):bc=bc.masked_fill(~demo_mask[j],-1e9)
                    expert=F.cross_entropy(bc,labels[j])
                    loss=(expert+.4*F.mse_loss(pred,R[ix])) if u<16 else loss+weight*expert
                optim.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),.65);optim.step()
        steps+=len(X);ends=max(1,int(torch.stack(dones).sum()))
        row=dict(phase='ppo_bc' if weight else 'ppo',update=u+1,environment_steps=steps,M=c.M,B=B,beta=c.beta,
                 qualification=int((A==3).sum())/ends,conformance=float(torch.cat(rewards).sum())/ends,
                 imitation_weight=weight,completed=ends,loss=float(loss.detach()),elapsed_s=time.perf_counter()-start)
        rows.append(row)
        with curve.open('a' if u else 'w') as stream:
            w=csv.DictWriter(stream,row)
            if not u:w.writeheader()
            w.writerow(row)
    tmp=root/(stem+'.tmp');torch.save(net.cpu().state_dict(),tmp);tmp.replace(root/(stem+'.pt'))
    curve.replace(root/(stem+'.csv'))
    return dict(name=stem,transitions=steps,seconds=rows[-1]['elapsed_s'],peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                size=size,updates=len(rows),schedule_updates=updates,horizon=horizon,seed=seed,reward='qualification' if long_regime else 'latent_conforming_delivery',warm_start=variant!='vanilla')

def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('results/round2_models'))
    p.add_argument('--jobs',nargs='+');p.add_argument('--updates',type=int,default=320)
    p.add_argument('--size',type=int,default=1024);p.add_argument('--horizon',type=int,default=8)
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS);a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    jobs=a.jobs or [n+':full' for n in REGIMES]+['general:'+v for v in VARIANTS[1:]]
    for seed in a.seeds:
        for pair in jobs:
            regime,var=pair.split(':');path=a.out/f'{regime}_{var}_{seed}.json'
            if path.exists():continue
            torch.cuda.reset_peak_memory_stats();row=train(a.out,regime,var,seed,a.updates,a.size,a.horizon)
            path.write_text(json.dumps(row,allow_nan=False));print(row,flush=True)
if __name__=='__main__':main()

