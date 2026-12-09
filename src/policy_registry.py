"""Deployment entry point. Prices have units of qualified modules per station-second."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from ariac_cell_sim import CELL,cell_decisions
from control import pack,tree
from fast_belief import arrays as legacy,resolve
from invariant_belief import arrays
from masc_value import accept_payoff
from train_price import SEEDS,SPActor,GAMMA

BASE={'MASC-Cell':'MASC-Cell','Rolling-SPT':'Rolling-Heuristic','FIFO-Fixed':'FIFO-Fixed'}
POLICIES=tuple([f'{mode}-SP-MASC' for mode in ('PD','Pooled','Matched')]+list(BASE)+
               [f'{mode}-SP-LG-PPO' for mode in ('PD','Pooled','Matched')]+['LG-PPO-EqBudget','A2C','PPO-Lagrangian'])

def ledger(orders,B,is_tree=False):
    z,mm,nn=pack(orders)
    x,mask,unc,d=(legacy if is_tree else arrays)(CELL,B,z)
    ix=np.flatnonzero(unc)
    if len(ix):
        means=mm[ix].copy();counts=nn[ix].copy()
        means[:,-1]=z[ix,3];counts[:,-1]=z[ix,2]
        mask[ix,3]=resolve(CELL,means,counts);x[ix,18]=mask[ix,3]
    return z,mm,nn,x,mask,d

def fee_features(x,rho):
    w=rho[:,[0,1,1,2]]*[1.2,2.5,1.5,4.]
    return np.ascontiguousarray(np.column_stack((x,w/[.30,.40,.25,.30])),dtype=np.float32)

@lru_cache(maxsize=256)
def load_actor(folder,recipe,seed,device):
    if recipe=='lag':
        from train_cell_ppo_lag import ShiftActor
        net=ShiftActor()
    else:net=SPActor()
    path=Path(folder)/f'{recipe}_{seed}.pt'
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.to(device).eval()

def remaining(detail,acts):
    k,n=detail[:,0],detail[:,1];mn=np.maximum(0,detail[:,6]-n)
    return np.column_stack((1.2*np.maximum(1,np.maximum(mn,k-1+(n==0))+(acts==0)),2.5*k+1.5*(acts==2),np.full(len(n),4.)))

@dataclass
class Controller:
    name:str
    weights:str='weights/v4'
    seeds:tuple=SEEDS
    device:str='cpu'
    recipe:str='full'
    static:object=None
    action_price:bool=True
    priority_price:bool=True
    def __post_init__(self):
        if self.name not in POLICIES:raise ValueError(self.name)
        if self.name.startswith(('Pooled','Matched')) and self.static is None:raise ValueError('frozen static station prices required')
    def prices(self,shifts):
        if self.name.startswith('PD-'):return np.array([s.price() for s in shifts])
        if self.name.startswith(('Pooled','Matched')):
            return np.array([self.static[s.tag] if isinstance(self.static,dict) else self.static for s in shifts],dtype=float)
        return np.zeros((len(shifts),3))
    def neural(self,inputs):
        recipe={'LG-PPO-EqBudget':'lg','A2C':'a2c','PPO-Lagrangian':'lag'}.get(self.name,self.recipe)
        x=torch.as_tensor(inputs,device=self.device)
        with torch.inference_mode():
            votes=[load_actor(self.weights,recipe,seed,self.device)(x) for seed in self.seeds]
            logits=torch.stack([pair[0] for pair in votes]).mean(0)
            values=torch.stack([pair[1] if pair[1].ndim==1 else pair[1][:,0] for pair in votes]).mean(0)
            return logits.cpu().numpy(),values.clamp_min(0).cpu().numpy()
    def values(self,features,rho,public):
        z,mm,nn,x,mask,d=features
        if self.name.endswith('SP-MASC'):
            w=np.ascontiguousarray(rho[:,[0,1,1,2]]*[1.2,2.5,1.5,4.])
            q=np.empty((len(z),5));acts=np.zeros(len(z),dtype=np.int64)
            tree()(len(z),*[a.ctypes.data for a in (z,mask,w,q)])
            st=np.ascontiguousarray(z[:,[4,5,6,3,2,0,1]])
            accept_payoff(CELL,st,mask,acts,q,mm,nn,all_values=True)
            q[:,3]-=w[:,1]+w[:,3];q=np.where(mask,q,-np.inf)
            return q,None
        inp=fee_features(x,np.zeros_like(rho) if self.recipe=='price_blind' else rho)
        if self.name=='PPO-Lagrangian':inp=np.ascontiguousarray(np.column_stack((x,public)),dtype=np.float32)
        return self.neural(inp)
    def decide(self,shifts,orders):
        B=shifts[0].B
        if any(s.B!=B for s in shifts):raise ValueError('batch requires a single read budget')
        left=np.array([s.T-s.now if not s.cv else np.inf for s in shifts])
        rho=self.prices(shifts)
        if self.name in BASE:
            act,pr=cell_decisions(BASE[self.name],orders,B,left)
            return act,pr,rho
        tree_policy=self.name.endswith('SP-MASC')
        features=ledger(orders,B,tree_policy);mask,d=features[4:]
        public=np.array([s.public_state() for s in shifts]) if self.name=='PPO-Lagrangian' else None
        pa=rho if self.action_price else np.zeros_like(rho)
        pp=rho if self.priority_price else np.zeros_like(rho)
        logits,value=self.values(features,pa,public)
        if tree_policy:
            tie=np.array([3,1,0,2,4]);act=tie[logits[:,tie].argmax(1)];act=np.where(logits.max(1)>0,act,4)
        else:act=np.where(mask,logits,-np.inf).argmax(1)
        if self.action_price!=self.priority_price:logits,value=self.values(features,pp,public)
        if tree_policy:value=np.maximum(0.,logits[np.arange(len(act)),act])
        service=remaining(d,act)
        denom=(service*(1+12*pp)).sum(1) if tree_policy else np.where(pp.max(1)>0,service[np.arange(len(act)),pp.argmax(1)],service.max(1))
        late=2.5*d[:,0]+4+1.2*np.maximum(0,d[:,6]-d[:,1])>left+1e-12
        act=np.where(late,4,act);return act,np.where(act==4,0.,value/denom),rho
    def price_response(self,orders,B,directions):
        if self.name in BASE or self.name=='PPO-Lagrangian':raise ValueError('requires a price-conditioned policy')
        feat=ledger(orders,B,self.name.endswith('SP-MASC'));mask=feat[4]
        for u in directions:
            for scale in (0,.5,1,1.5,2):
                rho=np.broadcast_to(np.array(u)*GAMMA*scale,(len(orders),3))
                q,v=self.values(feat,rho,None)
                if self.name.endswith('SP-MASC'):
                    tie=np.array([3,1,0,2,4]);act=np.where(q.max(1)>0,tie[q[:,tie].argmax(1)],4)
                else:act=np.where(mask,q,-np.inf).argmax(1)
                yield dict(direction=list(u),scale=scale,action=act.tolist(),values=np.where(mask,q,None).tolist())
