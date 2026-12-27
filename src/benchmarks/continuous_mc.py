"""Off-grid Monte Carlo rollout of the reconstructed infinite-renewal controller, with the true continuous Gaussian innovations and full physical-space terminal gate."""
import numpy as np,csv
from core_model import Model,qualifies_many,spectral_batch
c=Model(beta=.95);pol=np.load('tmp/rev_policy.npz');x=pol['x'];s=pol['s'];O2=pol['obs2'];O1=pol['obs1'];C=pol['com2'];R=float(pol['root'][0])
N=len(O1)-1;S=120000
def interp1(grid,tab,ind,m):
    j=np.searchsorted(grid,m).clip(1,len(grid)-1);a=((m-grid[j-1])/(grid[j]-grid[j-1])).clip(0,1)
    return (1-a)*tab[ind,j-1]+a*tab[ind,j]
def run(m0,forced,randseed):
    rng=np.random.default_rng(randseed);n=np.full(S,2,int);m=np.full(S,float(m0));r=np.zeros(S,int)
    locked=np.zeros(S);f=np.zeros(S,int);vout=np.zeros(S);alive=np.ones(S,bool)
    for t in range(400):
        ix=np.flatnonzero(alive)
        if not len(ix):break
        u=n[ix];cur=m[ix];q=np.full((len(ix),5),-1e4);q[:,4]=0
        f1=np.flatnonzero(r[ix]==0);f2=np.flatnonzero(r[ix]==1)
        if len(f1):
            count=u[f1];z=cur[f1];q[f1,0]=interp1(x,O1,count,z)
            q[f1,1]=interp1(s,C,count,abs(z));q[f1,2]=np.where(count>0,R-.08,-1e4)
        if len(f2):
            ids=ix[f2];count=u[f2];lf=f[ids];ls=abs(locked[ids]);z=cur[f2]*np.where(locked[ids]<0,-1.,1.)
            j=np.searchsorted(s,ls).clip(1,len(s)-1);a=((ls-s[j-1])/(s[j]-s[j-1])).clip(0,1)
            k=np.searchsorted(x,z).clip(1,len(x)-1);b=((z-x[k-1])/(x[k]-x[k-1])).clip(0,1)
            q[f2,0]=((1-a)*((1-b)*O2[lf,count,j-1,k-1]+b*O2[lf,count,j-1,k])+a*((1-b)*O2[lf,count,j,k-1]+b*O2[lf,count,j,k]))
            q[f2,2]=np.where(count>0,interp1(s,C,lf,ls)-.08,-1e4)
            mm=np.column_stack([ls,z]);vv=np.column_stack([c.v(lf),c.v(count)])
            gates=np.array([2.,2.])
            yes=qualifies_many(mm,vv,gates,1.,.95)
            for block in np.array_split(np.flatnonzero(yes),max(1,int(yes.sum())//1024+1)):
                if len(block):q[f2[block],3]=spectral_batch(mm[block],vv[block],gates,1.,96)
        act=q.argmax(1);act=np.where(q.max(1)<=0,4,act)
        if t==0:act[:]=forced
        ob=ix[act==0];lk=ix[act==1];rej=ix[act==2];acc=ix[act==3]
        vout[ob]-=.08;vout[rej]-=.08;vout[acc]+=q[act==3,3]
        m[ob]+=rng.normal(size=len(ob))*np.sqrt(c.v(n[ob])-c.v(n[ob]+1));n[ob]+=1
        f[lk]=n[lk];locked[lk]=m[lk];r[lk]=1;n[lk]=0;m[lk]=0.
        n[rej]=0;m[rej]=0.;alive[ix[(act==3)|(act==4)]]=False
    assert not alive.any()
    return vout.mean(),vout.std(ddof=1)/np.sqrt(S),t
with open('continuous_mc.csv','w') as fp:
    w=csv.writer(fp);w.writerow('m forced mean se n seed iterations'.split())
    for i,m in enumerate([0.,1.]):
        for a in [1,0]:
            seed=840911+10*i+a;v,e,t=run(m,a,seed);w.writerow([m,['OBS','COM'][a],v,e,S,seed,t]);fp.flush()
