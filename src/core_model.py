"""Gaussian SIIC. All probabilities refer to the unnormalised full intersection."""
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, pi, sqrt
from statistics import NormalDist


import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr, wofz, erfinv


@dataclass(frozen=True)
class Model:
    M: int = 2
    a: float = 2.
    b: float = 1.
    tau: float = 1.
    sigma: float = .5
    beta: float = .85
    old: tuple = ()  # each old cell is (mean, variance, individual half-width)
    gates: tuple = ()  # empty means homogeneous
    def __post_init__(self):
        if self.M < 2 or min(self.a,self.b,self.tau,self.sigma) <= 0 or not 0 < self.beta < 1:
            raise ValueError("invalid model parameters")
        if self.gates and (len(self.gates)!=self.M or min(self.gates)<=0):
            raise ValueError("supply one positive individual limit per component")
        if any(v<=0 or a<=0 for _,v,a in self.old):
            raise ValueError("invalid old component")

    def gate(self,r):
        return self.gates[r] if self.gates else self.a

    def v(self,n):
        return self.sigma**2/(n+(self.sigma/self.tau)**2)

    @property
    def vmax(self):
        p=(1+self.beta)/2
        z=NormalDist().inv_cdf(p) if .5<p<1 else sqrt(2)*erfinv(self.beta)
        return (self.b/z)**2

    @property
    def oldv(self):
        return sum(v for _,v,_ in self.old)

    def cells(self,means,counts):
        return list(self.old)+[(m,self.v(n),self.gate(i)) for i,(m,n) in enumerate(zip(means,counts,strict=True))]


def mass(mean,v,a):
    sd=np.sqrt(v)
    m=np.abs(mean)
    return ndtr((a-m)/sd)-ndtr((-a-m)/sd)


def bounds(means,vs,aa,b):
    p=mass(means,vs,aa)
    group=mass(np.sum(means,axis=-1),np.sum(vs,axis=-1),b)
    return np.maximum(0,group-np.sum(1-p,axis=-1)),np.minimum(group,np.prod(p,axis=-1))


def two_quality(cells,b):
    (m,v,a),(u,w,d)=cells
    sd=sqrt(v)
    def integrand(x):
        hi=min(d,b-x)
        lo=max(-d,-b-x)
        if lo>=hi:return 0.
        return np.exp(-.5*((x-m)/sd)**2)/(sqrt(2*pi)*sd)*(ndtr((hi-u)/sqrt(w))-ndtr((lo-u)/sqrt(w)))
    pts=sorted({p for p in (-d-b,d-b,-d+b,d+b,m-6*sd,m,m+6*sd) if -a<p<a})
    return quad(integrand,-a,a,points=pts,epsabs=3e-13,epsrel=3e-13,limit=160)[0]


def characteristic(m,v,a,t):
    """Integral of exp(itx) against a clipped Gaussian; stable on either tail."""
    sd=np.sqrt(v)
    l=(-a-m)/sd
    u=(a-m)/sd
    def tail(z,direction):
        # Reflection to positive real erfcx argument prevents overflow.
        return .5*np.exp(-.5*z*z+1j*t*(m+sd*z))*wofz((direction*t*sd+1j*direction*z)/sqrt(2))
    full=np.exp(1j*t*m-.5*v*t*t)
    # Avoid evaluating the negative-real erfcx branches.
    def edge(z):
        direction=np.where(z>=0,1.,-1.)
        return tail(z,direction)
    return np.where(l>=0,edge(l)-edge(u),np.where(u<=0,edge(u)-edge(l),full-edge(l)-edge(u)))


def spectral_batch(means,vs,aa,b,order=128):
    """Fourier series of the sum window over the full support of the clipped sum."""
    A=float(np.sum(aa))
    if b>=A:return np.prod(mass(means,vs,aa),axis=-1)
    t=np.arange(1,order+1)*pi/A
    weights=2*np.sin(t*b)/(t*A)
    val=np.prod(mass(means,vs,aa),axis=-1)*b/A
    phi=np.ones((*means.shape[:-1],order),dtype=complex)
    for i,a in enumerate(aa):
        phi*=characteristic(means[...,i,None],vs[...,i,None],a,t)
    return val+np.sum(phi.real*weights,axis=-1)


def quality(cells,b,tol=2e-10):
    m,v,a=np.asarray(cells,dtype=float).T
    if b>=sum(a):return float(np.prod(mass(m,v,a)))
    if len(cells)==2:return two_quality(cells,b)
    if len(cells)==1:return float(mass(m[0],v[0],min(a[0],b)))
    # Product Fourier tail: |phi_j| <= 2 max_{[-a,a]} f_j / t
    # by integration by parts including both boundary jumps. Integral test
    # bounds the sum of n^(-M-1) from the first omitted harmonic.
    K=len(cells)
    peaks=np.exp(-.5*(np.maximum(abs(m)-a,0)**2)/v)/np.sqrt(2*pi*v)
    log_c=np.sum(np.log(np.maximum(2*peaks*sum(a)/pi,1e-300)))
    order=max(16,ceil(np.exp((log_c+np.log(2/(pi*K*tol)))/K)))
    if order>1500000:raise ArithmeticError("spectral order exceeds requested precision budget")
    if order<4096:return float(np.clip(spectral_batch(m,v,a,b,order),0,1))
    A=float(sum(a))
    value=np.prod(mass(m,v,a))*b/A
    for start in range(1,order+1,2048):
        t=np.arange(start,min(start+2048,order+1))*pi/A
        prod=np.ones(t.shape,dtype=complex)
        for mj,vj,aj in cells:prod*=characteristic(mj,vj,aj,t)
        value+=np.sum(prod.real*2*np.sin(t*b)/(t*A))
    return float(np.clip(value,0,1))


def qualifies_many(means,vs,aa,b,beta):
    """Exact decisions by intersection bounds and bounded Fourier remainder."""
    means=np.asarray(means)
    vs=np.broadcast_to(vs,means.shape)
    aa=np.asarray(aa)
    low,high=bounds(means,vs,aa,b)
    yes=low>=beta
    ambiguous=np.flatnonzero((low<beta)&(high>=beta))
    A=sum(aa)
    k=len(aa)
    for start in range(0,len(ambiguous),256):
        ix=ambiguous[start:start+256]
        mm,vv=means[ix],vs[ix]
        for order in (16,40,96,256):
            if not len(ix):break
            val=spectral_batch(mm,vv,aa,b,order)
            peaks=np.exp(-.5*np.maximum(abs(mm)-aa,0)**2/vv)/np.sqrt(2*pi*vv)
            err=2/(pi*k)*np.prod(2*peaks*A/(pi*order),axis=-1)+2e-13
            yes[ix]=val>=beta
            unresolved=abs(val-beta)<=err
            ix,mm,vv=ix[unresolved],mm[unresolved],vv[unresolved]
        for j,mrow,vrow in zip(ix,mm,vv):
            yes[j]=quality(list(zip(mrow,vrow,aa)),b)>=beta
    return yes


def water(k,t,model):
    d,rem=divmod(t,k)
    return (k-rem)*model.v(d)+rem*model.v(d+1)


def constrained_water(k,t,n,model):
    if k==1:return model.v(t)
    return water(k,t,model) if n<=ceil(t/k) else model.v(n)+water(k-1,t-n,model)


def frontier(k,vfix,pfix,model):
    """Necessary sum-only/individual ledger frontier; no independence assumption between gates."""
    if pfix+2e-14<model.beta or vfix>=model.vmax:return np.inf
    # Continuous water solution followed by one integer balancing correction.
    t=max(0,int(np.floor(k*k*model.sigma**2/(model.vmax-vfix)-k*(model.sigma/model.tau)**2)))
    if water(k,t,model)+vfix<=model.vmax+2e-15*model.tau**2:return t
    lo,hi=t,max(t+1,2*t)
    while water(k,hi,model)+vfix>model.vmax+2e-15*model.tau**2:hi=2*hi+1
    while hi-lo>1:
        mid=(hi+lo)//2
        if water(k,mid,model)+vfix<=model.vmax+2e-15*model.tau**2:hi=mid
        else:lo=mid
    return hi


def ledger(model,k,n,m,h,vfix,pfix):
    N=frontier(k,vfix,pfix,model)
    slack=n+h-N
    pc=pfix*mass(m,model.v(n),model.gate(model.M-k))
    commit=k>1 and h>=frontier(k-1,vfix+model.v(n),pc,model)
    # A next observation can be retained or ultimately discarded. Bound both.
    observe=h>0 and slack>=0 and (h-1>=N or vfix+constrained_water(k,n+h,n+1,model)<=model.vmax+2e-14*model.tau**2)
    return dict(global_infeasible=slack<0,reject_cut=(n==0 or h<N),commit_cut=not commit,
                observe_cut=not observe,discard_slack=slack)
