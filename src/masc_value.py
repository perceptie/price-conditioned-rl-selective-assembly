"""Native bounded replacement tree on a normalized posterior ledger."""
import os
import ctypes
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
@lru_cache(maxsize=1)
def backend():
    binary='demonstrator_tree.so' if os.environ.get('SIIC_FROZEN_DEMONSTRATOR')=='1' else 'replacement_tree.so'
    if os.environ.get('SIIC_PREBLOCK_TREE')=='1':binary='replacement_tree_preblock.so'
    lib=ctypes.CDLL(str(ROOT/'build'/binary))
    ptr=ctypes.c_void_p
    lib.tree_create.argtypes=[ctypes.c_double]*4+[ctypes.c_int,ptr]
    lib.tree_create.restype=ptr
    lib.tree_destroy.argtypes=[ptr]
    lib.tree_batch.argtypes=[ptr,ctypes.c_int,ptr,ptr,ctypes.c_int,ptr,ptr]
    return lib

class Planner:
    def __init__(self,c):
        self.lib=backend()
        gates=np.array([c.gate(i)/c.tau for i in range(c.M)])
        self.handle=self.lib.tree_create(c.b/c.tau,c.beta,c.vmax/c.tau**2,(c.sigma/c.tau)**2,c.M,gates.ctypes.data)
    def __del__(self):
        if hasattr(self,"handle"):self.lib.tree_destroy(self.handle)

@lru_cache(maxsize=32)
def planner(c):return Planner(c)

def score_array(c,states,masks,mode=0):
    states=np.ascontiguousarray(states,dtype=np.float64)
    masks=np.ascontiguousarray(masks,dtype=np.uint8)
    n=len(states)
    values=np.empty((n,5));actions=np.empty(n,dtype=np.int64)
    engine=planner(c)
    engine.lib.tree_batch(engine.handle,n,states.ctypes.data,masks.ctypes.data,mode,values.ctypes.data,actions.ctypes.data)
    return actions,values

def choose(name,s,d):
    c=s.model
    if "_native_state" in d:
        state=np.ascontiguousarray(d["_native_state"][:,[4,5,6,3,2,0,1]])
    else:
        state=torch.stack((s.sm/c.tau,s.sv/c.tau**2,s.p,s.m/c.tau,s.n,s.r,s.h),dim=1).cpu().numpy()
    modes={"MASC w/o Mean-Conditioned Commit":1,"MASC w/o Early Rejection":2,"MASC w/o Paid Replacement":3}
    actions,values=score_array(c,state,d["mask"].cpu().numpy(),modes.get(name,0))
    if np.any(d["mask"].cpu().numpy()[:,3]):
        accept_payoff(c,state,d["mask"].cpu().numpy(),actions,values,s.means.cpu().numpy()/c.tau,s.counts.cpu().numpy())
    return torch.from_numpy(actions).to(s.device),values


def accept_payoff(c,states,mask,actions,q,means,counts,all_values=False):
    """Order actions by full terminal Q. Bounds settle every comparison outside the overlap."""
    from core_model import bounds,spectral_batch,quality
    contenders=q[:,[0,1,2,4]].max(axis=1)
    ix=np.flatnonzero(mask[:,3] & (np.ones(len(mask),bool) if all_values else ((contenders>=c.beta)&(contenders<=q[:,3]+2e-6))))
    if not len(ix):return
    mm=means[ix].copy();nn=counts[ix].copy()
    mm[:,-1]=states[ix,3];nn[:,-1]=states[ix,4]
    vv=c.v(nn)/c.tau**2;aa=np.array([c.gate(j)/c.tau for j in range(c.M)])
    if c.old:
        old=np.asarray([(m/c.tau,v/c.tau**2,a/c.tau) for m,v,a in c.old])
        mm=np.column_stack([np.broadcast_to(old[:,0],(len(ix),len(old))),mm])
        vv=np.column_stack([np.broadcast_to(old[:,1],(len(ix),len(old))),vv]);aa=np.r_[old[:,2],aa]
    lo,hi=bounds(mm,vv,aa,c.b/c.tau)
    val=(lo+hi)*.5
    target=contenders[ix]
    def unresolved():
        if all_values:return hi-lo>1e-7
        return (lo<=target+1e-11)&(hi>=target-1e-11)&(hi-lo>1e-10)
    A=float(aa.sum());M=len(aa)
    peaks=np.exp(-.5*np.maximum(abs(mm)-aa,0)**2/vv)/np.sqrt(2*np.pi*vv)
    for order in (32,96,256):
        todo=np.flatnonzero(unresolved())
        if not len(todo):break
        for block in np.array_split(todo,max(1,(len(todo)+127)//128)):
            est=spectral_batch(mm[block],vv[block],aa,c.b/c.tau,order)
            error=(2/(np.pi*M))*np.prod(2*peaks[block]*A/(np.pi*order),axis=1)+2e-13
            lo[block]=np.maximum(lo[block],est-error);hi[block]=np.minimum(hi[block],est+error)
            val[block]=np.clip(est,lo[block],hi[block])
    for i in np.flatnonzero(unresolved()):
        val[i]=quality(list(zip(mm[i],vv[i],aa)),c.b/c.tau)
    q[ix,3]=val
    actions[ix]=np.where(val>=contenders[ix]-1e-11,3,np.argmax(q[ix],axis=1))

