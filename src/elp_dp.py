"""Exhaustive, ledger-pruned Bellman induction on a finite Gaussian belief grid.

Each frozen component's mean/count is kept. Gaussian probability in each
Voronoi bin is integrated exactly; the two exterior bins receive both tails.
A grid solution is a numerical approximation to the continuous-state optimum.
"""
import argparse, csv, itertools, json, os, time
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.special import ndtr
from core_model import Model, characteristic, constrained_water, mass, water, quality
from lg_ppo import scenario, budgets
from solvers import OBS,COM,REJ,ACC,ABT


def configurations():
    return {"norm":Model(),"cell2":Model(a=.2,b=.15,tau=.1,sigma=.05),
            "cell4":Model(a=.2,b=.15,tau=.1,sigma=.05,old=((0.,.002,.2),)*2)}


class GridDP:
    def __init__(self,c,B,G,folder,align=False):
        self.align=align
        self.c,self.B,self.G,self.folder=c,B,G,folder
        self.x=np.linspace(-4.5*c.tau,4.5*c.tau,G)
        self.center=G//2
        self.edges=(self.x[:-1]+self.x[1:])/2
        self.pmat=[]
        self.folder.mkdir(parents=True,exist_ok=True)
        self.aa=np.array([a for _,_,a in c.old]+[c.gate(i) for i in range(c.M)])
        self.order=max(128,round(8*sum(self.aa)/np.sqrt(c.v(B))))
        self.A=sum(self.aa)
        self.freq=np.arange(1,self.order+1)*np.pi/self.A
        self.coeff=2*np.sin(self.freq*c.b)/(self.freq*self.A)
        self.oldmass=1.
        for m,v,a in c.old:
            self.coeff=self.coeff*characteristic(m,v,a,self.freq)
            self.oldmass*=mass(m,v,a)
        for n in range(B+1):
            sd=np.sqrt(c.v(n)-c.v(n+1))
            cdf=ndtr((self.edges[None,:]-self.x[:,None])/sd)
            self.pmat.append(np.diff(cdf,axis=1,prepend=0.,append=1.).T.copy())
        self.native=None
        if os.getenv("SIIC_DP_BACKEND")=="native":
            from native_backend import Native
            self.native=Native(self.pmat)
        self.actions_done=0
        self.q_checks=0
        self.max_q_discrepancy=0.

    @lru_cache(None)
    def basis(self,r,n):
        a=self.c.gate(r)
        v=self.c.v(n)
        return characteristic(self.x[:,None],v,a,self.freq),mass(self.x,v,a)

    def terminal(self,counts):
        c=self.c
        # If every legal individual gate is essentially certain on the
        # entire grid, the union bound gives a tight enclosure simultaneously
        # for all grid cells. Resolve threshold straddlers independently.
        tail=sum(1-mass(m,v,a) for m,v,a in c.old)+sum(1-mass(self.x[-1],c.v(n),c.gate(r)) for r,n in enumerate(counts))
        if tail<1e-13:
            total=sum(m for m,_,_ in c.old)
            for _ in counts:total=np.asarray(total)[...,None]+self.x
            upper=mass(total,c.oldv+sum(c.v(n) for n in counts),c.b)
            vals=upper-tail/2
            for key in np.argwhere((upper>=c.beta)&(upper-tail<=c.beta)):
                vals[tuple(key)]=quality(c.cells(self.x[key],counts),c.b)
            return vals
        base,atom=self.basis(0,counts[0])
        for r in range(1,len(counts)-1):
            factor,p=self.basis(r,counts[r])
            base=base[...,None,:]*factor
            atom=atom[...,None]*p
        final,p=self.basis(len(counts)-1,counts[-1])
        rank=base.ndim
        val=(base*self.coeff)@final.T
        vals=val.real+self.oldmass*c.b/self.A*atom[...,None]*p
        # Near-threshold cells, where Fourier truncation could change the
        # reward discontinuity, are checked by an independent tighter integral.
        sd=np.sqrt([c.v(n) for n in counts]+[v for _,v,_ in c.old])
        M=len(sd)
        bound=2/(np.pi*M)*np.prod(2*self.A/(np.sqrt(2*np.pi)*sd*np.pi*self.order))
        # Use local density peaks to tighten the rigorous tail bound.
        fs=1.
        for r,n in enumerate(counts):
            fac=np.exp(-.5*np.maximum(abs(self.x)-c.gate(r),0)**2/c.v(n))
            fs=np.asarray(fs)[...,None]*fac
        borderline=np.argwhere(abs(vals-c.beta)<=bound*fs+1e-12)
        for key in borderline:
            ix=tuple(key)
            refined=quality(c.cells(self.x[key],counts),c.b,2e-11)
            self.max_q_discrepancy=max(self.max_q_discrepancy,abs(refined-vals[ix]))
            self.q_checks+=1
            vals[ix]=refined
        return np.clip(vals,0,1)

    def solve(self,prefix=()):
        c,B,G=self.c,self.B,self.G
        r=len(prefix)
        k=c.M-r
        limit=B-sum(prefix)
        vf=c.oldv+sum(c.v(n) for n in prefix)
        shape=(G,)*(r+1)
        fresh=np.zeros((limit+1,2)+shape[:-1])
        if water(k,limit,c)+vf>c.vmax+1e-14*c.tau**2:return fresh
        terminal={}
        edges={}
        gains={}
        child={}
        for n in range(limit+1):
            if k==1:
                if vf+c.v(n)<=c.vmax+1e-14*c.tau**2:
                    q=self.terminal(prefix+(n,))
                    terminal[n]=np.stack([q>=c.beta,np.where(q>=c.beta,q,0.)])
                    if self.align and n:
                        from boundary import boundary_terms
                        edges[n]=boundary_terms(q,c.beta,self.x,np.sqrt(c.v(n-1)-c.v(n)))
            else:child[n]=self.solve(prefix+(n,))
        prev={}
        maps={}
        for h in range(limit+1):
            current={}
            next_gains={}
            for n in range(limit-h+1):
                total=n+h
                if water(k,total,c)+vf>c.vmax+1e-14*c.tau**2:continue
                vals=np.zeros((2,)+shape)
                act=np.full(vals.shape,ABT,dtype=np.uint8)
                def offer(x,action):
                    better=x>vals
                    np.copyto(vals,x,where=better)
                    act[better]=action
                if n in terminal and not self.align:offer(terminal[n],ACC)
                if k>1:offer(child[n][h],COM)
                if n and water(k,h,c)+vf<=c.vmax+1e-14*c.tau**2:
                    offer(fresh[h][...,None],REJ)
                follow=prev.get(n+1)
                if h and follow is not None and (constrained_water(k,total,n+1,c)+vf<=c.vmax+1e-14*c.tau**2 or water(k,h-1,c)+vf<=c.vmax+1e-14*c.tau**2):
                    expectation=self.native.observe(follow,n) if self.native else follow@self.pmat[n]
                    if self.align and n+1 in gains:
                        from boundary import add_correction
                        add_correction(expectation,edges[n+1],gains[n+1])
                    offer(expectation,OBS)
                if self.align and n in terminal:
                    if n in edges:
                        from boundary import boundary_gains
                        next_gains[n]=boundary_gains(vals,edges[n],c.beta)
                    win=(terminal[n]>0)&(terminal[n]>=vals)
                    np.copyto(vals,terminal[n],where=win)
                    act[win]=ACC
                # A final paid observation may occur before a free sequence
                # of irrevocable commitments. Its terminal threshold is a
                # discontinuity on the current mean axis as well.
                if self.align and k>1 and h==0 and n>0 and vf+c.v(n)+(k-1)*c.v(0)<=c.vmax+1e-14*c.tau**2:
                    from boundary import boundary_terms,boundary_gains
                    seq=prefix+(n,)+(0,)*(k-1)
                    q=self.terminal(seq)[(slice(None),)*(r+1)+(self.center,)*(k-1)]
                    edges[n]=boundary_terms(q,c.beta,self.x,np.sqrt(c.v(n-1)-c.v(n)))
                    reset=np.broadcast_to(fresh[0][...,None],vals.shape)
                    next_gains[n]=boundary_gains(reset,edges[n],c.beta)
                if n==0:fresh[h]=vals[...,self.center]
                current[n]=vals
                if n==0:act=act[...,self.center,None]
                # Pack both objective-specific actions into one byte.
                maps[f"h{h}_n{n}"]=act[0]+8*act[1]
                self.actions_done+=act.size
            prev=current
            gains=next_gains
        key="_".join(map(str,prefix)) or "root"
        np.savez_compressed(self.folder/(key+".npz"),**maps)
        return fresh

    def run(self):
        start=time.perf_counter()
        vals=self.solve()
        c=self.c
        cfg=dict(M=c.M,a=c.a,b=c.b,tau=c.tau,sigma=c.sigma,old=c.old,beta=c.beta,
                 backend="C++17/OpenMP" if self.native else "NumPy/BLAS",aligned_acceptance_windows=self.align,Bmax=self.B,G=self.G,grid=self.x.tolist(),seconds=time.perf_counter()-start,
                 gate_refinements=self.q_checks,max_refined_gate_difference=self.max_q_discrepancy,
                 action_entries=self.actions_done,objectives=["J","D"],root={B:vals[B].tolist() for B in range(self.B+1)},
                 ties="abort at zero; accept, commit, reject, observe at positive ties")
        (self.folder/"meta.json").write_text(json.dumps(cfg,allow_nan=False))
        return cfg


def main():
    from dataclasses import replace
    p=argparse.ArgumentParser()
    p.add_argument("--align",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--grid",type=int,required=True)
    p.add_argument("--cases",nargs="+",required=True)
    p.add_argument("--beta",type=float,nargs="+",default=[.75,.85,.9,.94,.96])
    p.add_argument("--budget",type=int,default=30)
    a=p.parse_args()
    if a.grid<5 or a.grid%2!=1:raise ValueError("odd grid >=5 required")
    for label in a.cases:
        template=configurations().get(label) or scenario(int(label))
        for beta in a.beta:
            c=replace(template,beta=beta)
            folder=a.out/f"{label}_{beta:g}_{a.budget}_{a.grid}"
            if (folder/"meta.json").exists():continue
            row=GridDP(c,a.budget,a.grid,folder,a.align).run()
            print(label,beta,a.grid,row["seconds"],row["root"][a.budget],flush=True)
if __name__=="__main__":main()
