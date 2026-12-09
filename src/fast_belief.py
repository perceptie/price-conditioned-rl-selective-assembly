"""Shared CPU/CUDA normalized ledger and exact intersection fallback."""
import ctypes as C
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from core_model import mass,qualifies_many

@lru_cache(maxsize=256)
def params(c,B):
    old=[(m/c.tau,v/c.tau**2,a/c.tau) for m,v,a in c.old]
    p=np.array([mass(m,v,a) for m,v,a in old])
    return np.array([c.M,B,1,(c.sigma/c.tau)**2,c.b/c.tau,c.beta,c.vmax/c.tau**2,
                     sum(m for m,v,a in old),sum(v for m,v,a in old),p.prod(),sum(1-p),len(old),0,
                     *[c.gate(i)/c.tau for i in range(c.M)],*[t for oldcell in old for t in oldcell]],dtype=np.float64)

@lru_cache(None)
def native():
    lib=C.CDLL(str(Path(__file__).resolve().parents[1]/'build/ledger_features.so'))
    lib.cpu_features.argtypes=[C.c_int,C.c_int]+[C.c_void_p]*6
    return lib

def resolve(c,means,counts):
    vv=c.v(counts)/c.tau**2
    aa=np.array([c.gate(i)/c.tau for i in range(c.M)])
    if c.old:
        old=np.array([(m/c.tau,v/c.tau**2,a/c.tau) for m,v,a in c.old])
        means=np.column_stack([np.broadcast_to(old[:,0],(len(means),len(old))),means])
        vv=np.column_stack([np.broadcast_to(old[:,1],(len(means),len(old))),vv])
        aa=np.r_[old[:,2],aa]
    return qualifies_many(means,vv,aa,c.b/c.tau,c.beta)

def arrays(c,B,z):
    size=len(z);x=np.empty((size,28),np.float32);mask=np.empty((size,5),np.bool_)
    ambiguous=np.empty(size,np.uint8);d=np.empty((size,9))
    native().cpu_features(size,z.shape[1],*[t.ctypes.data for t in (z,params(c,B),x,mask,ambiguous,d)])
    return x,mask,ambiguous,d

def describe_cpu(s):
    c=s.model;size=s.size
    z=np.empty((size,8));z[:,0]=s.r.numpy();z[:,1]=s.h.numpy();z[:,2]=s.n.numpy()
    z[:,3]=s.m.numpy()/c.tau;z[:,4]=s.sm.numpy()/c.tau;z[:,5]=s.sv.numpy()/c.tau**2
    z[:,6]=s.p.numpy();z[:,7]=-np.log(z[:,6].clip(1e-300))
    x,mask,uncertain,detail=arrays(c,s.B,z)
    ix=np.flatnonzero(uncertain)
    if len(ix):
        means=s.means.numpy()[ix]/c.tau;counts=s.counts.numpy()[ix].copy()
        means[:,-1]=z[ix,3];counts[:,-1]=z[ix,2]
        mask[ix,3]=resolve(c,means,counts);x[ix,18]=mask[ix,3]
    legal=np.column_stack((z[:,1]>0,z[:,0]<c.M-1,z[:,2]>0,mask[:,3],np.ones(size,bool)))
    detail[:,3]*=c.tau**2;detail[:,4]*=c.tau
    d={k:torch.from_numpy(detail[:,j]) for j,k in enumerate(('k','n','h','v','a','p','N','C','slack'))}
    d.update(_native_state=z,mask=torch.from_numpy(mask),legal=torch.from_numpy(legal),features=torch.from_numpy(x),accept=torch.from_numpy(mask[:,3]))
    return d

class CudaPopulation:
    def __init__(self,c,B,size):
        from cuda_env import launch
        self.c,self.B,self.size=c,B,size
        self.z=torch.zeros(size,12+2*c.M,dtype=torch.double,device='cuda')
        self.cfg=torch.as_tensor(params(c,B),device='cuda')
        self.x=torch.empty(size,28,device='cuda')
        self.mask=torch.empty(size,5,dtype=torch.bool,device='cuda')
        self.uncertain=torch.empty(size,dtype=torch.bool,device='cuda')
        assert len(c.old)<=2
        self.step(torch.full((size,),4,device='cuda'),torch.randn(size,5,device='cuda'))
    def step(self,action,random):
        from cuda_env import launch
        reward=torch.empty(self.size,device='cuda')
        launch('advance',self.size,self.z.shape[1],self.z,self.cfg,action,random,reward)
        return reward
    def features(self):
        from cuda_env import launch
        launch('features',self.size,self.z.shape[1],self.z,self.cfg,self.x,self.mask,self.uncertain)
        ix=np.flatnonzero(self.uncertain.cpu().numpy())
        if len(ix):
            ids=torch.as_tensor(ix,device='cuda')
            rows=self.z[ids].cpu().numpy();m=self.c.M
            means=rows[:,12:12+m].copy();counts=rows[:,12+m:12+2*m].copy()
            means[:,-1]=rows[:,3];counts[:,-1]=rows[:,2]
            hit=torch.as_tensor(resolve(self.c,means,counts),device='cuda')
            self.mask[ids,3]=hit;self.x[ids,18]=hit.float()
        legal=torch.stack((self.z[:,1]>0,self.z[:,0]<self.c.M-1,self.z[:,2]>0,self.mask[:,3],self.mask[:,4]),1)
        return dict(features=self.x,mask=self.mask,legal=legal)

