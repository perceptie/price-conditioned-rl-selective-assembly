"""One shared lot prior, frozen within each order."""
import numpy as np,torch
from scipy.special import ndtri
from evaluate import uniform
from core_model import Model,mass,qualifies_many
from fast_belief import arrays
from masc_value import score_array,accept_payoff
from lot_control import score,terminal
torch.set_num_threads(1);torch.set_num_interop_threads(1)
S=200;B=8;M=4;beta=.85;b=np.sqrt(2.);c=Model(M=4,b=b);aa=np.full(M,2.);seed=604173
def run(mu,ctrl,w):
    # Snapshot the lot prior at order entry. Candidate likelihoods from every measured
    # accepted and discarded part are accumulated exactly once across completed orders.
    P=np.full(S,4.);eta=np.zeros(S);kshift=np.arange(S)
    for k in range(40):
        ids=40*kshift+k;pred=eta/P if ctrl in ('gate','anticip') else np.full(S,mu if ctrl=='oracle' else 0.)
        P=P.copy();eta=eta.copy();r=np.zeros(S,int);n=r.copy();j=r.copy();h=r.copy()+B
        ns=np.zeros((S,M),int);ys=np.zeros((S,M));good=np.ones(S,bool);ts=np.zeros(S);acc=n.copy();qual=n.copy();alive=good.copy()
        lockmean=np.full(S,np.nan);rejectmean=np.zeros(S);nrej=n.copy();nrpos=n.copy();nrneg=n.copy();pobs=n.copy();nobs=n.copy()
        for step in range(2*B+8):
            ix=np.flatnonzero(alive)
            if not len(ix):break
            rr=r[ix];idx=np.arange(len(ix));N=ns[ix];v=.25/(N+.25);zero=ys[ix]/(N+.25)
            adj=zero+v*pred[ix,None];m=adj if ctrl in ('oracle','anticip') else zero
            fixed=np.arange(M)[None,:]<rr[:,None];p=mass(m,v,aa);pf=np.where(fixed,p,1.).prod(1)
            z=np.column_stack([rr,h[ix],n[ix],m[idx,rr],(m*fixed).sum(1),(v*fixed).sum(1),pf,-np.log(pf.clip(1e-300))])
            _,mk,_,_=arrays(c,B,z)
            end=np.flatnonzero(rr==3)
            if len(end):mk[end,3]=qualifies_many(adj[end],v[end],aa,b,beta)
            st=z[:,[4,5,6,3,2,0,1]].copy(order='C')
            if ctrl in ('iid','gate'):
                a,q=score_array(c,st,mk)
            else:
                st[:,0]+=(M-rr)*pred[ix];st[:,3]-=pred[ix]
                a,q=score(np.column_stack([st,pred[ix]]),mk,np.ones(4),np.full(4,.5),aa,b)
            ixgate=np.flatnonzero(mk[:,3])
            if len(ixgate):
                alt=q[ixgate][:,[0,1,2,4]].max(1)
                val=terminal(adj[ixgate],v[ixgate],aa,b,alt)
                a[ixgate]=np.where(val>=alt-1e-11,3,np.argmax(np.where(mk[ixgate,:],q[ixgate],-1e30)[:,[0,1,2,4]],axis=1))
                # Nonterminal competitors have labels 0,1,2,4 (ABT cannot beat an eligible ACC).
            xx=mu+ndtri(uniform(seed,ids[ix],rr,j[ix],0,0))
            ob=ix[a==0];lk=ix[a==1];re=ix[a==2];ac=ix[a==3]
            if len(ob):
                y=xx[a==0]+.5*ndtri(uniform(seed,ids[ob],r[ob],j[ob],n[ob]+1,1))
                sums=ys[ob,r[ob]];t=n[ob];P[ob]+=(t+1)/(.25+t+1)-t/(.25+t)
                eta[ob]+=(sums+y)/(.25+t+1)-sums/(.25+t)
                ys[ob,r[ob]]+=y;ns[ob,r[ob]]+=1;n[ob]+=1;h[ob]-=1
            physical=adj[idx,rr]
            first=(rr==0)&(n[ix]-(a==0)>0)
            np.add.at(pobs,ix[first&(physical>0)],1);np.add.at(nobs,ix[first&(physical<=0)],1)
            ff=(rr==0)&(a==2);jj=ix[ff];nrej[jj]+=1;rejectmean[jj]+=physical[ff];nrpos[ix[ff&(physical>0)]]+=1;nrneg[ix[ff&(physical<=0)]]+=1
            ff=(rr==0)&(a==1);lockmean[ix[ff]]=physical[ff]
            for act,who in [(1,lk),(3,ac)]:
                good[who]&=abs(xx[a==act])<=2;ts[who]+=xx[a==act]
            acc[ac]=1;qual[ac]=good[ac]&(abs(ts[ac])<=b)
            r[lk]+=1;n[lk]=0;j[lk]=0;n[re]=0;ys[re,r[re]]=0.;ns[re,r[re]]=0;j[re]+=1
            alive[ix[(a==3)|(a==4)]]=False
        assert not alive.any() and min(h)>=0
        for t in range(S):w.writerow([mu,ctrl,t,k+1,acc[t],qual[t],B-h[t],pred[t],lockmean[t],nrej[t],rejectmean[t],nrpos[t],nrneg[t],pobs[t],nobs[t]])
