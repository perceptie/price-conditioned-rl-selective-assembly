"""Regenerative two-stage Bellman equation. Integrate affine interpolants against Gaussian, and align the discontinuous acceptance endpoints. The per-candidate reading grid ends at N. There is no overall reading budget or limit on replacements."""
import sys,csv,json,math,time,os
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.special import ndtr
from scipy.sparse import csr_matrix
from scipy.integrate import quad
from scipy.optimize import brentq
from core_model import Model,quality,mass,characteristic
from boundary import boundary_terms
G,N=int(sys.argv[1]),int(sys.argv[2]);aligned=int(sys.argv[3]);optimistic=int(sys.argv[4]) if len(sys.argv)>4 else 0
c=Model(beta=.95);x=np.linspace(-4.5,4.5,G);dx=x[1]-x[0];C=G//2;cost=.08
s=np.unique(np.r_[x[C:][x[C:]<=2.55],1.,0.])
export=os.getenv('EXPORT_POLICY')=='1'
if export:
    obs2=np.zeros((N+1,N+1,len(s),G),np.float32)
    obs1=np.zeros((N+1,G));com2=np.zeros((N+1,len(s)))
pdf=lambda z:np.exp(-.5*z*z)/np.sqrt(2*np.pi)
def kernel(n):
    sd=(c.v(n)-c.v(n+1))**.5
    if aligned:
        z=(x[None,:]-x[:,None])/sd;p=np.diff(ndtr(z),axis=1)
        right=(sd*(pdf(z[:,:-1])-pdf(z[:,1:]))-(x[None,:-1]-x[:,None])*p)/dx
        a=np.zeros((G,G));a[:,:-1]=p-right;a[:,1:]+=right;a[:,0]+=ndtr(z[:,0]);a[:,-1]+=ndtr(-z[:,-1])
    else:
        a=np.diff(ndtr(((x[1:]+x[:-1])/2-x[:,None])/sd),axis=1,prepend=0.,append=1.)
    a[a<1e-16]=0.;a/=a.sum(1,keepdims=True)
    return csr_matrix(a)
K=[kernel(n) for n in range(N)]
a=4.;freq=np.arange(1,193)*np.pi/a;coef=2*np.sin(freq)/(freq*a)
@lru_cache(None)
def basis(n,first):
    g=s if first else x
    return characteristic(g[:,None],c.v(n),2.,freq),mass(g,c.v(n),2.)
def rewards(f):
    vals=[None]*(N+1);terms=[None]*(N+1)
    for n in range(N+1):
        if c.v(f)+c.v(n)>c.vmax:continue
        u,p=basis(f,True);v,r=basis(n,False)
        vals[n]=(u*coef)@v.T;vals[n]=vals[n].real+p[:,None]*r/4
        if aligned and n:
            # A smooth interpolant needs the continuum integral of the jump. Subtract
            # its affine grid interpolation across both crossing cells, add the exact step.
            rows=[];qs=vals[n];sd=(c.v(n-1)-c.v(n))**.5
            for j,y in enumerate(qs):
                ok=np.flatnonzero(y>=.95)
                if not len(ok):
                    h=y.argmax()
                    if h==0 or h==G-1 or y[h]<.94:continue
                    t2=(y[h-1]+y[h+1]-2*y[h])/2;t1=(y[h+1]-y[h-1])/2
                    if t2>=0 or t1*t1-4*t2*(y[h]-.95)<=0:continue
                    roots=np.sort(np.roots([t2,t1,y[h]-.95]).real)
                    if np.max(abs(roots))>1:continue
                    lo,hi=x[h]+dx*roots
                    rows.append((j,h,ndtr((hi-x)/sd)-ndtr((lo-x)/sd)));continue
                for i,t in [(ok[0],-1),(ok[-1],1)]:
                    if i+t<0 or i+t==G:continue
                    # quadratic interpolation at the crossing
                    h=np.clip(i,1,G-2);coef2=np.polyfit([-1,0,1],y[h-1:h+2]-.95,2)
                    roots=np.roots(coef2);rt=[x[h]+dx*u.real for u in roots if abs(u.imag)<1e-8 and min(x[i],x[i+t])-1e-10<=x[h]+dx*u.real<=max(x[i],x[i+t])+1e-10]
                    root=rt[0] if rt else x[i]+(x[i+t]-x[i])*(.95-y[i])/(y[i+t]-y[i])
                    lo,hi=sorted([x[i],x[i+t]]);zl=(lo-x)/sd;zu=(hi-x)/sd;p=ndtr(zu)-ndtr(zl)
                    right=(sd*(pdf(zl)-pdf(zu))-(lo-x)*p)/dx
                    interp=right if t==-1 else p-right
                    true=ndtr(zu)-ndtr((root-x)/sd) if t==-1 else ndtr((root-x)/sd)-ndtr(zl)
                    rows.append((j,i,true-interp))
            terms[n]=rows
    return vals,terms
def solve(reward,terms,second):
    F=len(s) if second else 1;R=np.zeros(F)
    for it in range(20):
        cap=np.full((F,G),float(optimistic));pr=np.zeros_like(cap)
        for n in range(N,-1,-1):
            if n==N:
                alt=np.maximum(cap,(R-cost)[:,None]);der=np.where(alt>cap,1.,0.)
                ob=np.full_like(cap,-100.)
            else:
                ob=(K[n]@v.T).T-cost;d=(K[n]@vp.T).T
                if second and aligned and terms[n+1]:
                    for j,i,p in terms[n+1]:
                        ob[j]+=p*max(0.,.95-prev_alt[j,i])
                        d[j]-=p*prev_der[j,i] if .95>prev_alt[j,i] else 0.
                alt=np.maximum(ob,0);der=np.where(ob>0,d,0.)
                if n:
                    take=(R-cost)[:,None]>alt
                    alt=np.maximum(alt,(R-cost)[:,None]);der=np.where(take,1.,der)
            rew=reward[n]
            if rew is not None:
                legal=rew>=.95 if second else rew>=0.
                take=legal&(rew>=alt);v=np.where(take,rew,alt);vp=np.where(take,0.,der)
            else:v=alt;vp=der
            prev_alt=alt;prev_der=der
            if export:
                if second:obs2[fixed_n,n]=ob
                else:obs1[n]=ob[0]
            if not second and n in [1,2,3,4]:data[n]=(v.copy(),ob.copy())
            if second and n==1:first_v=v.copy()
        root=v[:,C];res=np.max(abs(root-R))
        if res<3e-11:break
        R=np.clip(R+(root-R)/np.maximum(.01,1-vp[:,C]),0.,1.)
    assert res<1e-8,(it,res)
    return root,first_v if second else None
data={};commit=[];records={};t=time.monotonic()
for n in range(N+1):
    fixed_n=n
    q,terms=rewards(n);u,v=solve(q,terms,True)
    if export:com2[n]=u
    commit.append(np.interp(abs(x),s,u,right=0.)[None,:])
    if n in [1,2]:records[n]=dict(fresh=u.tolist(),first=v[[0,np.argmin(abs(s-1))]].tolist())
root,_=solve(commit,[None]*(N+1),False)
if export:np.savez('tmp/rev_policy.npz',x=x,s=s,obs2=obs2,obs1=obs1,com2=com2,root=root)
def direct(y,m,sd):
    # scipy QUADPACK, with all interpolation knots given explicitly
    fun=lambda z:float(np.interp(z,x,y))*math.exp(-.5*((z-m)/sd)**2)/(math.sqrt(2*math.pi)*sd)
    value,err=quad(fun,-4.5,4.5,points=x[1:-1],epsabs=1e-12,limit=G+30)
    return value+y[0]*ndtr((-4.5-m)/sd)+y[-1]*ndtr((m-4.5)/sd),err
rows=[]
for n in [1,2]:
    for ii,m in enumerate([0.,1.]):
        co=records[n]['fresh'][np.argmin(abs(s-m))]
        ob,err=direct(data[n+1][0][0],m,(c.v(n)-c.v(n+1))**.5)
        stage,e=direct(records[n]['first'][ii],0.,(c.v(0)-c.v(1))**.5)
        rows.append(dict(G=G,N=N,aligned=aligned,upper=optimistic,n=n,m=m,COM=co,OBS=ob-cost,REJ=root[0]-cost,ABT=0.,gap=ob-cost-co,root=root[0],quad_err=max(err,e),stage2_direct=max(0.,stage-cost),sec=time.monotonic()-t))
Path(f'rev_{G}_{N}_{aligned}_{optimistic}.json').write_text(json.dumps(rows,indent=2))
