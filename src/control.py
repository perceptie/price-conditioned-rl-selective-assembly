import ctypes as C
import time
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from ariac_cell_sim import CELL
from fast_belief import arrays,resolve
from invariant_belief import arrays as invariant_arrays
from masc_value import accept_payoff
def pack(orders):
    z=np.empty((len(orders),8));mm=np.zeros((len(orders),4));nn=np.zeros((len(orders),4))
    for i,o in enumerate(orders):
        z[i]=o.r,o.h,o.n,o.m/CELL.tau,o.fixed_mean,o.fixed_variance,o.fixed_product,o.sum_fail
        if o.r==3:
            for j,(m,n) in enumerate(o.locked):mm[i,j]=m/CELL.tau;nn[i,j]=n
    return z,mm,nn
from train_price import SPActor

@lru_cache()
def tree():
    fun=C.CDLL(str(Path(__file__).resolve().parents[1]/'build/sp_tree_v2.so')).tree_values
    fun.argtypes=[C.c_int]+[C.c_void_p]*4
    return fun

@lru_cache()
def actor(seed):
    net=SPActor()
    net.load_state_dict(torch.load(f'weights/sp_{seed}.pt',weights_only=True,map_location='cpu'))
    return net.eval()

def decide(policy,z,mm,nn,B,tleft,prices,rule='surplus',readtime=1.2,stochastic=False):
    is_tree=policy=='tree'
    x,mask,unc,d=(arrays if is_tree else invariant_arrays)(CELL,B,z)
    ix=np.flatnonzero(unc)
    if len(ix):
        mus=mm[ix].copy();ns=nn[ix].copy()
        mus[:,-1]=z[ix,3];ns[:,-1]=z[ix,2]
        mask[ix,3]=resolve(CELL,mus,ns);x[ix,18]=mask[ix,3]
    weights=np.ascontiguousarray(np.column_stack((readtime*prices[:,0],2.5*prices[:,1],1.5*prices[:,1],4*prices[:,2])))
    if is_tree:
        q=np.empty((len(z),5));acts=np.zeros(len(z),np.int64)
        tree()(len(z),*[a.ctypes.data for a in (z,mask,weights,q)])
        st=np.ascontiguousarray(z[:,[4,5,6,3,2,0,1]])
        accept_payoff(CELL,st,mask,acts,q,mm,nn,all_values=True)
        q[:,3]-=weights[:,1]+weights[:,3]
        q=np.where(mask,q,-np.inf)
        # ACC wins positive ties. ABT wins zero surplus.
        order=np.array([3,1,0,2,4])
        acts=order[q[:,order].argmax(1)]
        value=q.max(axis=1);acts=np.where(value>0,acts,4)
    else:
        inp=np.ascontiguousarray(np.column_stack((x,weights/[.30,.40,.25,.30])),dtype=np.float32)
        seeds=(1381,2731,4621) if policy=='ensemble' else (int(policy),)
        with torch.inference_mode():
            votes=[actor(s)(torch.from_numpy(inp)) for s in seeds]
        acts=np.where(mask,np.mean([v[0].numpy() for v in votes],axis=0),-np.inf).argmax(1)
        value=np.maximum(0.,np.mean([v[1].numpy() for v in votes],axis=0))
    k,n=d[:,0],d[:,1];mx=np.maximum(0,d[:,6]-n)
    ins=readtime*np.maximum(1,np.maximum(mx,k-1+(n==0))+(acts==0))
    trans=2.5*k+1.5*(acts==2);weld=np.full(len(n),4.)
    remaining=np.stack((ins,trans,weld),axis=1)
    rr=prices[:,:3]
    bottleneck=np.where(rr.max(1)>0,remaining[np.arange(len(n)),rr.argmax(1)],remaining.max(1))
    index=value/bottleneck
    if rule=='stage':index=z[:,0]+np.minimum(.99,index)
    elif rule=='weighted':index=value/(remaining*(1+rr*12)).sum(1)
    index=np.where(acts==4,0,index)
    # Fixed service case has a deterministic lower bound. Positive lognormal
    # support extends to zero, so no remaining-time impossibility mask there.
    if not stochastic:
        bad=2.5*k+4+readtime*mx>tleft+1e-12
        acts=np.where(bad,4,acts);index=np.where(bad,0,index)
    return acts,index
