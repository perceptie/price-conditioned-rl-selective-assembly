"""Heterogeneous ARIAC cell: original resource event calendar, CRN by immutable physical component ID."""
import sys,csv,math,itertools,os
from functools import lru_cache
import numpy as np,torch
from scipy.special import ndtri,ndtr
from core_model import mass,qualifies_many,spectral_batch
from ariac_cell_sim import Shift,DURATION,RESOURCE
from hetero_base import score,terminal
from cell import Cell as TimedCell
from control import tree
import ctypes as C
from scipy.special import ndtri

a=np.full(4,2.);b=1.5;cap=(b/ndtri(.925))**2;mask64=(1<<64)-1
def uni(seed,e,r,j,n,ch):
    v=(((e<<35)|(r<<27)|(j<<15)|(n<<3)|ch)+seed*0x9E3779B97F4A7C15)&mask64
    v=((v^(v>>30))*0xBF58476D1CE4E5B9)&mask64;v=((v^(v>>27))*0x94D049BB133111EB)&mask64
    return (((v^(v>>31))>>11)+.5)/2**53
@lru_cache(maxsize=500000)
def zval(seed,e,r,j,n,ch):return float(ndtri(uni(seed,e,r,j,n,ch)))
class Cell(TimedCell):
    def __init__(self,seed,B,seq,ts,ss,params):
        super().__init__(seed,'busy'+str(B),params)
        self.seqid=seq;self.ts=ts;self.ss=ss
    def complete(self,o,job):
        if job in ('recycle','finish'):
            # Stored truth is in base-cell volts for the original finish test.
            return super().complete(o,job)
        res=RESOURCE[job];assert self.busy[res]==(o.key,job) and o.waiting==job
        self.busy[res]=None;o.waiting='';self.start(res)
        r=o.r;i=self.seqid[r];tau=self.ts[r];sigma=self.ss[r];lam=(sigma/tau)**2
        x=tau*zval(self.seed,o.key,i,o.j,0,0)
        if job=='read':
            self.num['read_done']+=1
            assert o.h>0
            y=x+sigma*zval(self.seed,o.key,i,o.j,o.n+1,1)
            o.m+=(y-o.m)/(o.n+1+lam);o.n+=1;o.h-=1
        else:
            v=sigma**2/(o.n+lam);p=float(mass(o.m,v,2.))
            o.fixed_mean+=o.m;o.fixed_variance+=v;o.fixed_product*=p;o.sum_fail+=1-p
            o.locked.append((o.m,o.n));o.truth.append(.1*x);o.r+=1;o.m=0.;o.n=0;o.j=0;o.touched=False
            if o.r==4:self.request(o,'finish');return
        self.schedule(self.now,'decide',o.key)
def tables(ts,ss,B):
    lam=(ss/ts)**2;V=ss[:,None]**2/(lam[:,None]+np.arange(2*B+3))
    W=np.zeros((5,B+1,2*B+2))
    for r in range(4):
        for n in range(B+1):
            cnt=np.zeros(4-r,int);cnt[0]=n
            for h in range(2*B+2):
                var=ss[r:]**2/(cnt+lam[r:]);W[r,n,h]=var.sum()
                cnt[np.argmax(var-ss[r:]**2/(cnt+1+lam[r:]))]+=1
    return V,W
def geometry(case,matched=True):
    if case not in ('sensor','spread'):raise ValueError(case)
    tau=np.array([1.,1.,1.,1.] if case=='sensor' else [1.23,1.23,.7,.7])
    sigma=np.array([.8,.8,.25,.25]) if case=='sensor' else tau*.5
    if matched:
        if case=='sensor':sigma*=.5/np.sqrt(np.mean(sigma**2))
        else:
            factor=1/np.sqrt(np.mean(tau**2));tau*=factor;sigma*=factor
    return tau,sigma

def run(case,order,B,mode,params=None, *, seeds, condition):
    from isolation import resource_mode
    types=('NNAA' if case=='sensor' else 'HHLL')
    perm=[];seen=set()
    for ch in order:
        i=next(j for j,c in enumerate(types) if c==ch and j not in seen);perm.append(i);seen.add(i)
    ts0,ss0=geometry(case)
    ts=ts0[perm];ss=ss0[perm];V,W=tables(ts,ss,B)
    shift_class = resource_mode(Cell, condition)
    if mode=='pd':
        geom=C.CDLL('./build/sp_tree_v2.so').tree_geometry
        geom.argtypes=[C.c_void_p]*2
        geom(ts.ctypes.data,ss.ctypes.data)
    shifts=[shift_class(j,B,perm,ts,ss,params) for j in seeds];active=shifts[:]
    while active:
        jobs=[(s,s.advance()) for s in active];jobs=[(s,o) for s,o in jobs if o is not None]
        if not jobs:break
        active=[s for s,o in jobs];objs=[o for s,o in jobs];count=len(jobs);ii=np.arange(count)
        states=np.array([(o.fixed_mean,o.fixed_variance,o.fixed_product,o.m,o.n,o.r,o.h,0.) for o in objs]);sf,vf,pf,m,nn,rr,hh,_=states.T
        n=nn.astype(int);r=rr.astype(int);h=hh.astype(int);k=4-r;v=V[r,n];p=mass(m,v,2.)
        imin=(W[r,0,:B+1]+vf[:,None]<=cap+1e-12).argmax(1)
        imin=np.where((W[r,0,B]+vf<=cap+1e-12)&(pf>=.85-1e-12),imin,B+1)
        cmin=(W[r+1,0,:B+1]+(vf+v)[:,None]<=cap+1e-12).argmax(1)
        cmin=np.where((W[r+1,0,B]+vf+v<=cap+1e-12)&(pf*p>=.85-1e-12),cmin,B+1)
        # OBS can retain the present part or recycle it after this paid read.
        obs=(h>0)&(pf>=.85-1e-12)&((h-1>=imin)|(vf+W[r,n+1,np.maximum(h-1,0)]<=cap+1e-12)) if n.max()<B else (h>0)&(pf>=.85-1e-12)&((h-1>=imin)|(vf+W[r,np.minimum(B,n+1),np.maximum(h-1,0)]<=cap+1e-12))
        mk=np.column_stack([obs,(r<3)&(h>=cmin),(n>0)&(h>=imin),np.zeros(count,bool),np.ones(count,bool)])
        end=np.flatnonzero(r==3);mm=np.zeros((count,4));vv=np.zeros((count,4))
        if len(end):
            for j in end:
                pairs=objs[j].locked+[(m[j],n[j])];mm[j]=[u for u,_ in pairs];vv[j]=V[np.arange(4),[y for _,y in pairs]]
            mk[end,3]=qualifies_many(mm[end],vv[end],a,b,.85)
        costs=np.zeros((count,4))
        if mode=='pd':
            prices=np.array([s.price() for s in active])
            costs=np.ascontiguousarray(prices[:,[0,1,1,2]]*[1.2,2.5,1.5,4.])
            z=np.ascontiguousarray(np.column_stack((r,h,n,m,sf,vf,pf,states[:,7])))
            q=np.empty((count,5));mk=np.ascontiguousarray(mk,dtype=np.bool_)
            tree()(count,*[arr.ctypes.data for arr in (z,mk,costs,q)])
            act=q.argmax(1)
        else:
            act,q=score(states,mk,ts,ss,a,b)
        base=2.5*k+4;minimum=np.maximum(0,imin-n)
        dur=np.column_stack([base+1.2*(1+np.maximum(k-1,np.maximum(0,minimum-1))),base+1.2*np.maximum(k-1,cmin),base+1.5+1.2*np.maximum(k,imin),base,np.ones(count)])
        # Resolve terminal preference under the controller's actual comparison rule.
        ix=np.flatnonzero(mk[:,3])
        if len(ix):
            sub=q[ix].copy();sub[:,3]=-1e100;pcost=costs[ix,1]+costs[ix,3]
            target=(sub/dur[ix]).max(1)*dur[ix,3]+pcost if mode=='rate' else sub.max(1)+pcost
            q[ix,3]=terminal(mm[ix],vv[ix],a,b,target)-pcost
        rate=np.where(mk,q/dur,-1e50)
        if mode=='rate':act=rate.argmax(1)
        else:
            # Preserve MASC's exact tie ordering; revisit ACC after terminal refinement.
            net=np.where(mk,q,-1e50);vbest=net.max(1)
            alt=np.argmax(net,1);act=np.where(net[ii,act]>=vbest-1e-11,act,alt)
            act=np.where(mk[:,3]&(net[:,3]>=vbest-1e-11),3,act)
            if mode=='pd':act=np.where(vbest>0,act,4)
        pr=np.maximum(0.,rate[ii,act]);bad=base+1.2*minimum>np.array([s.T-s.now for s in active])+1e-12;act[bad]=4;pr[bad]=0
        if mode=='pd':
            insp=1.2*np.maximum(1,np.maximum(minimum,k-1+(n==0))+(act==0))
            remaining=np.column_stack((insp,2.5*k+1.5*(act==2),np.full(count,4.)))
            pr=np.where(act==4,0.,np.maximum(0.,q[ii,act])/(remaining*(1+prices*12)).sum(1))
        for (s,o),ac,priority in zip(jobs,act,pr):o.priority=float(priority);s.act(o,ac)
    return [dict(case=case,order=order,B=B,mode=mode,**s.row(),arrival_stream_sha256=s.arrival_hash.hexdigest()) for s in shifts]
