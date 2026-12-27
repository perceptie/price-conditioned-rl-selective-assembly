"""Paired independent-order training with an exogenous per-order price process."""
import argparse, copy, csv, hashlib, json, os, resource, subprocess, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from lg_ppo import Actor
from ariac_cell_sim import CELL
from invariant_belief import CudaPopulation

SEEDS=(1381,2731,4621,6481,8017)
RECIPES=('full','no_switch','old_sampler','no_anchor','no_curriculum','price_blind','lg','a2c')
GAMMA=(.25,.15,.075)
class SPActor(Actor):
    def __init__(self):
        super().__init__()
        self.body[0]=nn.Linear(32,128)

class Prices:
    def __init__(self,n,device,generator,recipe,alpha=1.):
        self.n,self.dev,self.gen,self.recipe=n,device,generator,recipe
        self.cap=torch.tensor(GAMMA,device=device)
        self.station=self.draw()*alpha
        self.zero=self.rand(n)<.25
        self.switch=self.rand(n)<.5
        self.station[self.zero]=0

    def rand(self,*shape):
        return torch.rand(shape,generator=self.gen,device=self.dev)

    def draw(self):
        u=self.rand(self.n,6)
        if self.recipe=='old_sampler':
            heavy=u[:,0]>=.5
            return torch.stack((u[:,1]*torch.where(heavy,.25,.12)*torch.where(heavy&(u[:,3]>2/3),.04,1.),
                                u[:,2]*torch.where(heavy,.15,.10)*torch.where(heavy&(u[:,3]<1/3),.04,1.),
                                u[:,4]*torch.where(heavy,.075,.025)),1)
        group=(u[:,0]*8).long()
        # Bit masks 1..7 enumerate three axes, three faces and the volume.
        bits=torch.arange(3,device=self.dev)
        direction=((group+1)[:,None]>>bits)&1
        corner=(((u[:,4]*7).long()+1)[:,None]>>bits)&1
        return torch.where((group==7)[:,None],corner,u[:,1:4]*direction)*self.cap

    def update(self,done,alpha):
        zero=self.rand(self.n)<.25
        switching=self.rand(self.n)<.5
        changed=(~done)&(~self.zero)&self.switch&(self.rand(self.n)<.2)&(self.recipe!='no_switch')
        self.zero=torch.where(done,zero,self.zero)
        self.switch=torch.where(done,switching,self.switch)
        self.station=torch.where((done|changed)[:,None],self.draw()*alpha,self.station)
        self.station[self.zero]=0
        return changed

    def fees(self):
        station=self.station if self.recipe not in ('lg','a2c') else torch.zeros_like(self.station)
        return station[:,[0,1,1,2]]*station.new_tensor([1.2,2.5,1.5,4.])

def train(seed,recipe,warm,out,updates):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    price_rng=torch.Generator(device='cuda').manual_seed(4102+seed)
    net=SPActor()
    state=torch.load(warm,weights_only=True,map_location='cpu')
    state['body.0.weight']=F.pad(state['body.0.weight'],(0,4))
    net.load_state_dict(state)
    net=net.cuda()
    teacher=copy.deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.Adam(net.parameters(),lr=.00012,fused=True)
    scale=torch.tensor([.30,.40,.25,.30],device='cuda')
    size,horizon=384,12
    envs={};order=[];rows=[]
    def inputs(e,fees):
        return torch.cat((e.features()['features'],torch.zeros_like(fees) if recipe=='price_blind' else fees/scale),1)
    start=time.monotonic();gpu_samples=[]
    for u in range(updates):
        alpha=1. if recipe=='no_curriculum' else min(1.,u/720)
        entropy=.005 if recipe=='a2c' else .006-.001*min(u,720)/720-.003*max(0,u-720)/1079
        if not order:order=rng.permutation([8,12,16,24,32,64]).tolist()
        B=int(order.pop())
        if B not in envs:envs[B]=CudaPopulation(CELL,B,size),Prices(size,'cuda',price_rng,recipe,alpha)
        e,p=envs[B]
        xx=[];mm=[];aa=[];ll=[];vv=[];rr=[];dd=[];zz=[];qual=[];charged=[];sw=[];stations=[];switch_group=[];entropies=[];roots=[];legals=[]
        with torch.no_grad():
            for t in range(horizon):
                fees=p.fees();x=inputs(e,fees);mask=e.mask.clone()
                logits,value=net(x);logs=logits.masked_fill(~mask,-1e9).log_softmax(1)
                roots.append((e.z[:,0]==0)&(e.z[:,2]==0)&(e.z[:,1]==B));legals.append(mask.sum(0));entropies.append(-(logs.exp()*logs).sum(1).mean())
                stations.append(p.station.clone() if recipe not in ("lg","a2c") else torch.zeros_like(p.station));switch_group.append(p.switch & ~p.zero)
                act=(logs-torch.empty_like(logs).exponential_().log()).argmax(1)
                cost=torch.stack((fees[:,0],fees[:,1],fees[:,2],fees[:,1]+fees[:,3],fees[:,0]*0),1).gather(1,act[:,None])[:,0]
                realized=e.step(act,torch.randn(size,5,device='cuda'));done=act>=3
                xx.append(x);mm.append(mask);aa.append(act);vv.append(value);dd.append(done)
                ll.append(logs.gather(1,act[:,None])[:,0]);rr.append(realized-cost)
                zz.append((fees==0).all(1));qual.append(realized);charged.append(cost)
                sw.append(p.update(done,alpha))
            _,next_value=net(inputs(e,p.fees()))
            advantages=[];g=0.
            for t in reversed(range(horizon)):
                keep=~dd[t];g=rr[t]+keep*next_value-vv[t]+.97*keep*g
                advantages.append(g);next_value=vv[t]
            G=torch.cat(advantages[::-1]);V=torch.cat(vv);returns=G+V
            G=(G-G.mean())/(G.std()+1e-7)
            X,K,A,L,Z=map(torch.cat,(xx,mm,aa,ll,zz))
            anchor_dist=teacher(X)[0].masked_fill(~K,-1e9).softmax(1)
        a2c=recipe=='a2c'
        for epoch in range(1 if a2c else 2):
            for ix in torch.randperm(len(X),device='cuda').split(len(X) if a2c else 1536):
                logits,v=net(X[ix]);logs=logits.masked_fill(~K[ix],-1e9).log_softmax(1)
                action_log=logs.gather(1,A[ix,None])[:,0]
                ratio=(action_log-L[ix]).exp()
                actor_loss=-(action_log*G[ix]).mean() if a2c else -torch.minimum(ratio*G[ix],ratio.clamp(.8,1.2)*G[ix]).mean()
                vloss=(v-returns[ix]).square()
                if not a2c:vloss=torch.maximum(vloss,(V[ix]+(v-V[ix]).clamp(-.2,.2)-returns[ix]).square())
                loss=actor_loss+.5*vloss.mean()+entropy*(logs.exp()*logs).sum(1).mean()
                if recipe not in ('a2c','lg','no_anchor'):
                    ce=-(anchor_dist[ix]*logs).sum(1)
                    loss+=.05*(ce*Z[ix]).sum()/Z[ix].sum().clamp_min(1)
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),.5);opt.step()
        if u%12==0 or u==updates-1:
            readings=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
            gpu_samples.append(sum(int(line.split(',')[1]) for line in readings.splitlines() if line.split(',')[0].strip()==str(os.getpid())))
        current_prices=torch.cat(stations);groups=torch.cat(switch_group);root=torch.cat(roots)
        active_price=(current_prices!=0).any(1)
        hist=torch.stack([torch.histc(current_prices[:,i].cpu(),bins=10,min=0,max=cap) for i,cap in enumerate(GAMMA)]).int().cpu().tolist()
        group_means=[current_prices[select].mean(0).cpu().tolist() if bool(select.any()) else None for select in (active_price&groups,active_price&~groups)]
        rows.append(dict(update=u+1,B=B,scale=alpha,qualified=float(torch.cat(qual).sum()),ended=int(torch.cat(dd).sum()),
                         fees=float(torch.cat(charged).sum()),switches=int(torch.cat(sw).sum()),zero_fraction=float(Z.float().mean()),
                         root_actions=torch.bincount(A[root],minlength=5).cpu().tolist(),action_counts=torch.bincount(A,minlength=5).cpu().tolist(),
                         legal_counts=torch.stack(legals).sum(0).cpu().tolist(),action_entropy=float(torch.stack(entropies).mean()),
                         station_deciles=hist,switch_constant_nonzero_means=group_means,aborted=int((A==4).sum()),loss=float(loss.detach()),seconds=time.monotonic()-start))
    torch.cuda.synchronize()
    elapsed=time.monotonic()-start
    out.mkdir(parents=True,exist_ok=True)
    stem=f'{recipe}_{seed}'
    torch.save(net.cpu().state_dict(),out/(stem+'.pt'))
    with (out/(stem+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    report=dict(recipe=recipe,seed=seed,warm_sha256=hashlib.sha256(warm.read_bytes()).hexdigest(),updates=updates,
                transitions=updates*size*horizon,gradient_steps=updates*(1 if a2c else 6),seconds=elapsed,
                updates_s=updates/elapsed,transitions_s=updates*size*horizon/elapsed,device=torch.cuda.get_device_name(),
                rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,vram_peak_reserved=torch.cuda.max_memory_reserved(),
                vram_peak_allocated=torch.cuda.max_memory_allocated(),sampled_nvml_process_peak_mib=max(gpu_samples))
    (out/(stem+'.json')).write_text(json.dumps(report,indent=2));return report
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    p.add_argument('--recipe',choices=RECIPES,default='full')
    p.add_argument('--warm-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--updates',type=int,default=1800)
    a=p.parse_args();print(train(a.seed,a.recipe,a.warm_dir/f'cell_full_{a.seed}.pt',a.out,a.updates))
