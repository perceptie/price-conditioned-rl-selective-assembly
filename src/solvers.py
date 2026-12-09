"""Common belief interface and analytic policies. Action indices are stable on disk."""
from dataclasses import dataclass
import numpy as np
import torch
from core_model import Model, qualifies_many

OBS,COM,REJ,ACC,ABT=range(5)
ACTIONS=("observe","commit","reject","accept","abort")
FEATURES=28


def probability(m,v,a):
    z=torch.sqrt(2*v)
    return .5*(torch.erf((a-m)/z)+torch.erf((a+m)/z))


class Beliefs:
    """Batched independent partially assembled modules. Frozen posteriors are retained individually."""
    def __init__(self,model,B,size,device="cpu"):
        if not isinstance(B,(int,np.integer)) or B<0 or size<1:raise ValueError("require nonnegative integer budget and positive batch size")
        self.model,self.B,self.size,self.device=model,B,size,device
        self.h=torch.full((size,),B,device=device,dtype=torch.long)
        self.n=torch.zeros_like(self.h)
        self.r=torch.zeros_like(self.h)
        self.m=torch.zeros(size,device=device,dtype=torch.float64)
        self.sm=torch.zeros_like(self.m)+sum(x for x,_,_ in model.old)
        self.sv=torch.zeros_like(self.m)+model.oldv
        self.p=torch.ones_like(self.m)
        for m,v,a in model.old:self.p*=probability(self.m.new_tensor(m),self.m.new_tensor(v),a).item()
        self.counts=torch.zeros(size,model.M,device=device,dtype=torch.long)
        self.means=torch.zeros_like(self.counts,dtype=torch.float64)
        self.ar=torch.tensor([model.gate(i) for i in range(model.M)],device=device,dtype=self.m.dtype)
        self.index=torch.arange(size,device=device)

    def next(self,act,y_obs=None,innovation=None):
        obs=act==OBS
        com=act==COM
        reject=act==REJ
        n,v=self.n,self.model.v(self.n.double())
        lam=(self.model.sigma/self.model.tau)**2
        self.sm+=torch.where(com,self.m,0.)
        self.sv+=torch.where(com,v,0.)
        self.p*=torch.where(com,probability(self.m,v,self.ar[self.r]),1.)
        self.means[self.index,self.r]=self.m
        self.counts[self.index,self.r]=n
        newmean=self.m+(y_obs-self.m)/(n+1+lam) if y_obs is not None else self.m+innovation*(v-self.model.v(n.double()+1)).sqrt()
        self.m=torch.where(obs,newmean,torch.where(com|reject,0.,self.m))
        self.h-=obs.long()
        self.n=torch.where(com|reject,0,n+obs.long())
        self.r+=com.long()

    def exact_gate(self):
        cfg=self.model
        final=self.r==cfg.M-1
        v=cfg.v(self.n.double())
        group=probability(self.sm+self.m,self.sv+v,cfg.b)
        single=probability(self.m,v,self.ar[self.r])
        # Scalar product is an upper bound. Union bound via sum of failure
        # probabilities is obtained from the full retained state below.
        idx=torch.where(final & (torch.minimum(group,self.p*single)>=cfg.beta-1e-11))[0]
        result=torch.zeros_like(final)
        if not len(idx):return result
        mm=self.means[idx].clone()
        ns=self.counts[idx].clone()
        mm[:,-1]=self.m[idx]
        ns[:,-1]=self.n[idx]
        vv=cfg.v(ns.double())
        aa=self.ar
        if cfg.old:
            old=torch.tensor(cfg.old,device=self.device,dtype=mm.dtype)
            mm=torch.cat([old[:,0].expand(len(idx),-1),mm],1)
            vv=torch.cat([old[:,1].expand(len(idx),-1),vv],1)
            aa=torch.cat([old[:,2],aa])
        lo=group[idx]-(1-probability(mm,vv,aa)).sum(1)
        certain=lo>=cfg.beta+1e-11
        result[idx[certain]]=True
        ids=~certain
        if torch.any(ids):
            hit=qualifies_many(mm[ids].cpu().numpy(),vv[ids].cpu().numpy(),aa.cpu().numpy(),cfg.b,cfg.beta)
            result[idx[ids]]=torch.as_tensor(hit,device=self.device)
        return result


def tensor_water(model,k,t):
    d=torch.floor(t/k)
    e=t-k*d
    return (k-e)*model.v(d)+e*model.v(d+1)


def minimum(cfg,k,vfix,product):
    """Unconstrained integer water filling via analytic quadratic inversion on each unit interval."""
    cap=(cfg.vmax-vfix)/cfg.sigma**2
    lam=(cfg.sigma/cfg.tau)**2
    safe=cap.clamp_min(1e-14)
    d=torch.floor(k/safe-lam).clamp(0,1e12)
    # discrete total variance interpolates LINEARLY in remainder e.
    e=(k/(d+lam)-safe)*(d+lam)*(d+lam+1)
    t=k*d+torch.ceil(e-1e-10).clamp(min=0)
    return torch.where((cap>0)&(product>=cfg.beta-1e-12),t,1e15)


def describe(s):
    if s.m.device.type=="cpu":
        from fast_belief import describe_cpu
        return describe_cpu(s)
    c=s.model
    k=(c.M-s.r).double()
    n=s.n.double()
    h=s.h.double()
    v=c.v(n)
    a=s.ar[s.r]
    p=probability(s.m,v,a)
    N=minimum(c,k,s.sv,s.p)
    remain=(k-1).clamp_min(1)
    C=minimum(c,remain,s.sv+v,s.p*p)
    slack=n+h-N
    total=n+h
    forced=v*0+torch.minimum(tensor_water(c,k,total),torch.full_like(v,float("inf")))
    forced=torch.where((k>1)&(n+1>torch.ceil(total/k)),c.v(n+1)+tensor_water(c,remain,(h-1).clamp_min(0)),forced)
    obs=(h>=1)&(slack>=0)&((h-1>=N)|(s.sv+forced<=c.vmax+2e-14*c.tau**2))
    com=(k>1)&(h>=C)
    rej=(n>=1)&(h>=N)
    accept=s.exact_gate()
    # Abort is always legal; mask only the three continuations.
    mask=torch.stack([obs,com,rej,accept,torch.ones_like(obs)],1)
    legal=torch.stack([h>0,k>1,n>0,accept,torch.ones_like(obs)],1)
    scale=c.b+(s.sv+v).sqrt()
    clip=lambda x: x.clamp(-4,4)
    target=(n+h)/k
    reserved=torch.log((s.p/c.beta).clamp_min(1.00000001))/k
    feats=torch.stack([s.r/c.M,(k==1).double(),s.sv/c.vmax,s.sm/c.b,s.p.clamp_min(1e-12).log()/np.log(c.beta),
        n/(1+n),s.m/a,(s.sm+s.m)/scale,torch.sqrt(v/((c.vmax-s.sv)/k).clamp_min(1e-10*c.tau**2)),
        clip(1+p.clamp_min(1e-12).log()/reserved),h/max(1,s.B),clip(slack/(k+1)),clip((n-target)/(1+target)),
        clip((h-C)/(k+1)),clip((h-N)/(k+1)),(c.vmax-s.sv-v)/c.vmax,torch.zeros_like(n)+c.beta,
        torch.zeros_like(n)+c.b/(c.tau*np.sqrt(c.M)),accept.double(),s.m.abs()/c.b,(s.sm+s.m).abs()/c.b,
        torch.log1p(h/k),clip((torch.ceil(h/remain)-n-1)/(1+n)),s.m.abs()/c.tau,
        (s.sm+s.m)/((k-1+v/c.tau**2).clamp_min(.1).sqrt()*c.tau),p,((k-1)/2).clamp_max(1),
        (c.vmax-s.sv-forced)/c.vmax],1).clamp(-5,5).float()
    return dict(k=k,n=n,h=h,v=v,a=a,p=p,N=N,C=C,slack=slack,mask=mask,legal=legal,features=feats,accept=accept)


def policy(name,s,d):
    if name.startswith("MASC") or name=="training teacher":
        from masc_value import choose
        return choose(name,s,d)[0]
    if name=="Rolling-Heuristic":
        target=torch.floor((d["n"]+d["h"])/d["k"])
        reject=(d["n"]>=1)&(d["h"]>=d["k"])&(d["p"]<s.model.beta**(1/d["k"]))
        base=torch.where(d["n"]<target,OBS,torch.where(d["k"]>1,COM,ABT))
        return torch.where(d["accept"],ACC,torch.where(reject,REJ,base)).long()
    c=s.model
    k,n,h,v,a,p,N=[d[z] for z in ("k","n","h","v","a","p","N")]
    mask=d["mask"]
    obs,com,rej,accept,_=mask.T
    last=k==1
    choose=lambda cond,x,y:torch.where(cond,torch.as_tensor(x,device=s.device),torch.as_tensor(y,device=s.device))
    if name in ("Static Equal-Split","FIFO-Fixed"):
        target=s.B//c.M if name=="Static Equal-Split" else 1
        return choose((n<target)&(h>0),OBS,choose(last,choose(accept,ACC,ABT),COM)).long()
    if name=="Immediate-Commit":
        required=torch.maximum(torch.ones_like(N),N)
        final=choose(accept,ACC,choose((n<required)&obs,OBS,ABT))
        return choose(last,final,choose((n>=1)&com,COM,choose(obs,OBS,ABT))).long()
    if name=="Precision-Balancing":
        target=torch.floor((n+h)/k)
        return choose(last&accept,ACC,choose((n<target)&(h>0),OBS,choose(~last,COM,ABT))).long()
    bal=torch.floor(N/k)
    # Conditional chance that unseen independent components can compensate
    # the current signed offset, multiplied by the current marginal gate.
    def potential(m,var,remaining,extras):
        kk=(k-1).clamp_min(1)
        vf=s.sv+var+torch.where(last,0.,tensor_water(c,kk,remaining.clamp_min(0)))
        # Approximate centered certified mean interval; z_beta calibrated by
        # the exact centered two-sided target. Never used for certification.
        window=(c.b*(1-vf/c.vmax).clamp_min(0).sqrt()).clamp_min(0)
        spread=((k-1)*c.tau**2+(v-var).clamp_min(0)).clamp_min(1e-9*c.tau**2)
        chance=probability(s.sm+m,spread,window)*probability(m,var,a)*s.p
        draws=1+extras.clamp_min(0)/(1+kk)
        return -torch.expm1(draws*torch.log1p(-chance.clamp(0,1-1e-12)))
    surplus=(h-d["C"]).clamp(min=0,max=30)
    qcom=potential(s.m,v,h,surplus)
    newv=c.v(n+1)
    step=(v-newv).sqrt()
    # 3-node Gauss-Hermite expectation of one further measurement.
    qobs=(potential(s.m+1.7320508075688772*step,newv,h-1,surplus-1)+
          4*potential(s.m,newv,h-1,surplus-1)+
          potential(s.m-1.7320508075688772*step,newv,h-1,surplus-1))/6
    if name=="Myopic-KG":
        fresh_value=potential(torch.zeros_like(s.m),c.v(torch.zeros_like(n)),h,torch.zeros_like(h))
        bad=fresh_value>torch.maximum(qobs,qcom)+1e-9
        prefer=qobs>qcom+1e-9
    elif name=="Threshold-Screening":
        bad=p<c.beta**(1/k)
        prefer=n<torch.maximum(torch.ones_like(bal),bal)
    else:
        raise ValueError(f"unknown policy {name}")
    result=choose(com,COM,choose(obs,OBS,choose(rej,REJ,ABT)))
    result=choose(prefer&obs,OBS,result)
    result=choose(rej&bad,REJ,result)
    return choose(accept,ACC,result).long()
