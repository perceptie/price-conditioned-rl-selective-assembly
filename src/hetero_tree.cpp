// Bounded paid-replacement planning. Voltages are normalized by the fresh prior SD.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include <unordered_map>
using std::max; using std::min;
namespace {
constexpr double nodes[]={-2.85697001387,-1.35562617997,0,1.35562617997,2.85697001387};
constexpr double weights[]={.0112574113277,.222075922006,.533333333333,.222075922006,.0112574113277};
struct Normal {
    double table[8193];
    Normal(){for(int i=0;i<=8192;++i)table[i]=.5*std::erfc(-(i/1024.)/std::sqrt(2.));}
    double operator()(double x)const{
        const double u=min(8191.99999,std::abs(x)*1024);int i=int(u);
        double p=table[i]+(u-i)*(table[i+1]-table[i]);return x<0?1-p:p;
    }
} cdf;
double prob(double mu,double sd,double lo,double hi){
    if(lo>=hi)return 0;
    if(sd<1e-8)return mu>=lo&&mu<=hi;
    return cdf((hi-mu)/sd)-cdf((lo-mu)/sd);
}
struct Tree {
    double mu=0; std::vector<double> taus, sigmas; double tab[5][161]{};
    double read_cost=0,place_cost=0,recycle_cost=0,finish_cost=0;
    double b,beta,vmax,lambda,rad[2048],scale[2048];
    std::vector<double> gates, prior_suffix;
    std::unordered_map<uint64_t,double> finals, projected, resets;
    Tree(double b_,double beta_,double cap,double l,int M,const double* aa):b(b_),beta(beta_),vmax(cap),lambda(l),gates(aa,aa+M){
        prior_suffix.assign(M+1,1.);
        for(int j=M-1;j>=0;--j)prior_suffix[j]=prior_suffix[j+1]*prob(0,1.,-gates[j],gates[j]);
        for(int i=0;i<2048;++i){
            double var=vmax*i/2047.,lo=0,hi=b;
            if(i==0){rad[i]=1;}else{
                for(int t=0;t<35;++t){double m=(lo+hi)*.5;
                    if(prob(m,sqrt(var),-b,b)>=beta)lo=m;else hi=m;}
                rad[i]=(i==2047?0:(lo+hi)*.5/b);
            }
            lo=0;hi=9;double goal=beta+(1-beta)*i/2047.;
            for(int t=0;t<28;++t){double z=(lo+hi)*.5;if(2*cdf(z)-1<goal)lo=z;else hi=z;}
            scale[i]=(lo+hi)*(lo+hi)*.25;
        }
    }
    double v(int r,int n)const{return sigmas[r]*sigmas[r]/(n+pow(sigmas[r]/taus[r],2));}
    void init(const double* ts,const double* ss){
        int M=gates.size();taus.assign(ts,ts+M);sigmas.assign(ss,ss+M);
        for(int k=1;k<=M;++k){
            std::vector<int> ns(k);
            for(int h=0;h<=160;++h){
                double vtot=0,best=-1;int pick=0;
                for(int i=0;i<k;++i){int j=M-k+i;double v0=v(j,ns[i]);vtot+=v0;
                    if(v0-v(j,ns[i]+1)>best){best=v0-v(j,ns[i]+1);pick=i;}}
                tab[k][h]=vtot;++ns[pick];
            }
        }
        set_mu(0,true);
    }
    void set_mu(double d,bool force=false){
        if(mu==d&&!force)return;
        mu=d;finals.clear();projected.clear();resets.clear();
        for(int r=int(gates.size())-1;r>=0;--r)prior_suffix[r]=prior_suffix[r+1]*prob(mu,taus[r],-gates[r],gates[r]);
    }
    double water(int k,int h)const{return tab[k][std::clamp(h,0,160)];}
    double width(double a,double var,double pf)const{
        if(pf<=beta)return 0;
        double u=min(2046.999999,max(0.,(beta/pf-beta)/(1-beta)*2047));int i=int(u);
        double z2=scale[i]+(u-i)*(scale[i+1]-scale[i]);
        double j=2047*var*z2/(a*a);
        if(j>=2047)return 0;
        int t=int(j);return a*(rad[t]+(j-t)*(rad[t+1]-rad[t]));
    }
    int min_reads(int k,double vf,int budget)const{
#ifdef SIIC_FROZEN_DEMONSTRATOR
        int n=0;while(n<budget&&vf+water(k,n)>vmax)++n;
        return n;
#else
        if(budget<0)return 0;
        auto ptr=std::lower_bound(tab[k],tab[k]+budget+1,vmax-vf+1e-12,std::greater<double>());
        return int(ptr-tab[k]);
#endif
    }
    struct Window{double lo,hi;};
    Window window(double s,double vf,double pf,int n,double a)const{
        double vn=v(int(gates.size())-1,n),rs=width(b,vf+vn,pf),ri=width(a,vn,pf);
        if(rs<=0||ri<=0)return {0,0};
        return {max(-s-rs,-ri-mu),min(-s+rs,ri-mu)};
    }
    double price()const{return max(0.,(1+beta)*.5-place_cost-finish_cost);}
    // A retained candidate can be refined over a bounded prefix, including the terminal budget.
    double refine(double s,double vf,double pf,double m,int n,int h,double a)const{
        double best=-read_cost;
        for(int t: {1,2,4,h}){
            if(t<1||t>h)continue;
            auto w=window(s,vf,pf,n+t,a);
            best=max(best,price()*prob(m,sqrt(max(0.,v(int(gates.size())-1,n)-v(int(gates.size())-1,n+t))),w.lo,w.hi)-t*read_cost);
        }return best;
    }
    double final_observe(double s,double vf,double pf,double m,int n,int h,double a,double reset)const{
        if(h<=0)return 0;
        double sd=sqrt(v(int(gates.size())-1,n)-v(int(gates.size())-1,n+1));auto w=window(s,vf,pf,n+1,a);
        // Analytically integrate the entire discontinuous acceptance window. Use
        // Gaussian quadrature only for excess refinement value outside the window.
        double p=prob(m,sd,w.lo,w.hi);
        double value=reset+p*max(0.,price()-reset);
        for(int z=0;z<5&&h>1;++z){double y=m+sd*nodes[z];if(y>=w.lo&&y<=w.hi)continue;
            value+=weights[z]*max(0.,refine(s,vf,pf,y,n+1,h-1,a)-reset);
        }return min(1.,max(value-read_cost,refine(s,vf,pf,m,n,h,a)));
    }
    double last_fresh(double s,double vf,double pf,int h,int r,bool paid){
        if(h<0||pf<=beta)return 0.;
        // Deterministic lattice for suffix values only. Physical actions use exact gates.
        int is=min(1600,int(std::abs(s)*48+.5)),iv=min(2047,int(vf/vmax*240+.5));
        int ip=min(127,max(0,int((1-pf)/(1-beta)*48+.5)));
        if(iv>=240)return 0.;
        uint64_t key=((((((uint64_t(is)*2048+iv)*128+ip)*gates.size()+r)*2+paid)<<25)+h);
        key=(key<<1)+(mu!=0 && s<0);auto hit=finals.find(key);if(hit!=finals.end())return hit->second;
        s=(mu==0?1.:(s<0?-1.:1.))*is/48.;vf=iv*vmax/240.;pf=1-ip*(1-beta)/48.;
        double a=gates[r],ans=0;
        int base=min_reads(1,vf,h);
        int cap=paid?min(6,max(0,h-base)):0;
        for(int j=0;j<=cap;++j){int available=h-cap+j;
            ans=max(0.,final_observe(s,vf,pf,0,0,available,a,j?max(0.,ans-recycle_cost):0.));
#ifndef SIIC_FROZEN_DEMONSTRATOR
            double prior_q=pf*prob(mu,taus[r],-a,a)*prob(s,sqrt(vf+v(r,0)),-b,b);
            if(prior_q>=beta)ans=max(ans,prior_q-place_cost-finish_cost);
#endif
        }
        if(finals.size()>600000)finals.clear();
        finals.emplace(key,ans);return ans;
    }
    // The other unfilled slots follow a balanced ledger. Integrate their aggregate
    // posterior mean and retain the paid last-slot stopping tree at every node.
    double suffix(double s,double vf,double pf,int r,int h,bool paid){
        int k=int(gates.size())-r;if(k<=0||h<0||pf<beta)return 0;
        if(k==1)return last_fresh(s,vf,pf,h,r,paid);
#ifndef SIIC_FROZEN_DEMONSTRATOR
        if(h==0){double prior=pf*prior_suffix[r]*prob(s,sqrt(vf+water(k,0)),-b,b);return prior>=beta?max(0.,prior-k*place_cost-finish_cost):0;}
#endif
        if(vf+water(k,h)>vmax+1e-12)return 0;
        int is=min(1023,int(std::abs(s)*32+.5)), iv=min(510,int(vf/vmax*160+.5));
        int ip=min(127,max(0,int((1-pf)/(1-beta)*32+.5)));
        uint64_t key=((((((uint64_t(is)*512+iv)*128+ip)*gates.size()+r)*2+paid)<<25)+h);
        key=(key<<1)+(mu!=0 && s<0);auto found=projected.find(key);if(found!=projected.end())return found->second;
        s=(mu==0?1.:(s<0?-1.:1.))*is/32.;vf=iv*vmax/160.;pf=1-ip*(1-beta)/32.;
        double best=0;
        int others=k-1;
        for(int n:{1,max(1,h/k),max(1,(h+k)/(2*k))}){
            if(n*others>=h)continue;
            double vn=0,var=0,pass=1,offset=0;
            for(int j=r;j<r+others;++j){
                double vj=v(j,n),mj=v(j,0)-vj,sd=sqrt(mj);
                vn+=vj;var+=mj;
                double widthj=width(gates[j],vj,pow(pf,1./max(1,others)));
                double low=(-widthj-mu)/sd,hi=(widthj-mu)/sd;
                double pj=prob(0,sd,-widthj-mu,widthj-mu);
                pass*=pj;
                if(mu!=0 && pj>1e-12)offset+=sd*.3989422804014327*(exp(-low*low/2)-exp(-hi*hi/2))/pj;
            }
            vn/=others;var/=others;pass=pow(pass,1./others);
            if(pass<1e-9)continue;
            // Reserve future service for individual gate failures and optional
            // one-read screening. Regression of a truncated normal quantifies
            // the compensation achievable from a symmetric screening interval.
            int extra=max(0,h-n*k),reserve=paid?min(extra,int(std::round(extra*others/double(k+1)))):0;
            int attempts=others+reserve; double retention=others/double(attempts);
            double loz=0,hiz=9;for(int it=0;it<21;it++){double mid=(loz+hiz)/2;if(2*cdf(mid)-1<pass)loz=mid;else hiz=mid;} double gate=(loz+hiz)/2;
            if(paid&&reserve>0){
                double target=min(pass,retention),lo=0,hi=gate;
                for(int it=0;it<8;++it){double mid=.5*(lo+hi);if(2*cdf(mid)-1<target)lo=mid;else hi=mid;}
                gate=.5*(lo+hi);
            }
            double sel=max(1e-5,2*cdf(gate)-1);
            double scale=max(.015,1-2*gate*.3989422804014327*exp(-.5*gate*gate)/sel);
            double centered=(s+offset)*(paid&&reserve>0?scale:1);
            double spread=sqrt(others*var*scale);
            double completion=0;
            // Binomial chance of obtaining enough component-qualified candidates.
            if(pass>.999999)completion=1;
            else if(reserve>32)completion=cdf((attempts*pass-others+.5)/sqrt(attempts*pass*(1-pass)));
            else {double pm=pow(pass,attempts);completion=pm;
                for(int j=1;j<=reserve;++j){pm*=(attempts-j+1.)/j*(1-pass)/pass;completion+=pm;}}
            int left=h-others*n-reserve;
            double z=0;
            for(int j=0;j<5;++j)z+=weights[j]*last_fresh(centered+spread*nodes[j],vf+others*vn,pf,left,r+k-1,paid);
            // The projected plan reserves one read/recycle per screen and
            // n reads plus one transfer per retained intermediate slot.
            double planned=reserve*(read_cost+recycle_cost)+others*(n*read_cost+place_cost);
            best=max(best,z*min(1.,completion)-planned);
        }
        if(projected.size()>600000)projected.clear();
        projected.emplace(key,best);return best;
    }
    double lock(double s,double vf,double pf,double m,int n,int r,int h,bool paid){
        double indiv=prob(m+mu,sqrt(v(r,n)),-gates[r],gates[r]);
        return suffix(s+m,vf+v(r,n),pf*indiv,r+1,h,paid)-place_cost;
    }
    // When the two-read balanced ledger cannot yet cross the sum-only
    // frontier, a two-step comparison misses feasible retention plans.
    // Integrate complete read blocks at the minimum and available balanced
    // precision, applying exactly the same menu after a reset and a hold.
    bool needs_precision_block(double vf,int k)const{
#ifdef SIIC_FROZEN_DEMONSTRATOR
        return false;
#else
        return k>1 && vf+water(k,2*k)>vmax+1e-12;
#endif
    }
    double block_hold(double s,double vf,double pf,double mu,int n,int r,int h,bool paid){
        int k=int(gates.size())-r;
        double best=lock(s,vf,pf,mu,n,r,h,paid);
        int frontier=min_reads(k,vf,n+h);
        int required=(frontier+k-1)/k,balanced=(n+h)/k;
        int previous=-1;
        for(int target: {n+1,required,(required+balanced)/2,balanced}){
            if(target<=n||target-n>h||target==previous)continue;
            previous=target;
            double sd=sqrt(v(r,n)-v(r,target)),expected=0;
            for(int j=0;j<5;++j)
                expected+=weights[j]*lock(s,vf,pf,mu+sd*nodes[j],target,r,h-(target-n),paid);
            best=max(best,expected-(target-n)*read_cost);
        }
        return best;
    }
    double fresh(double s,double vf,double pf,int r,int h,bool paid){
        int k=int(gates.size())-r;
        if(k==1)return last_fresh(s,vf,pf,h,r,paid);
        if(h<1||vf+water(k,h)>vmax+1e-12||pf<beta)return 0;
        int is=min(1023,int(std::abs(s)*40+.5)),iv=min(510,int(vf/vmax*160+.5));
        int ip=min(127,max(0,int((1-pf)/(1-beta)*32+.5)));
        uint64_t key=((((((uint64_t(is)*512+iv)*128+ip)*gates.size()+r)*2+paid)<<25)+h);
        key=(key<<1)+(mu!=0 && s<0);auto found=resets.find(key);if(found!=resets.end())return found->second;
        s=(mu==0?1.:(s<0?-1.:1.))*is/40.;vf=iv*vmax/160.;pf=1-ip*(1-beta)/32.;
        int base=min_reads(k,vf,h);
        int cap=paid?min(6,max(0,h-max(base,k))):0;
        double F=0;
        for(int j=0;j<=cap;++j){int avail=h-cap+j;
            double val=0;
            for(int i=0;i<5;++i){
                double m=nodes[i]*sqrt(v(r,0)-v(r,1));
                bool block=needs_precision_block(vf,k);
                double keep=block?block_hold(s,vf,pf,m,1,r,avail-1,paid):lock(s,vf,pf,m,1,r,avail-1,paid);
                if(!block && avail>=k+1){
                    int n=min(max(2,avail/k),avail-k+1);
                    keep=max(keep,lock(s,vf,pf,m,n,r,avail-n,paid)-(n-1)*read_cost);
                }
                val+=weights[i]*max(max(0.,F-recycle_cost),keep);
            }F=max(0.,val-read_cost);
        }if(resets.size()>400000)resets.clear();resets.emplace(key,F);return F;
    }
    void score(double s,double vf,double pf,double m,int n,int r,int h,int mode,const uint8_t* mask,double* q){
        bool paid=mode!=3;int k=int(gates.size())-r;bool last=k==1;
        auto qr=[&](int available){return paid?fresh(s,vf,pf,r,available,paid):0.;};
        q[2]=mask[2]&&paid&&(mode!=2||n>=(n+h)/k)?qr(h)-recycle_cost:-1;
        q[3]=mask[3]?max(beta,min(prob(s+m,sqrt(vf+v(r,n)),-b,b),pf*prob(m+mu,sqrt(v(r,n)),-gates[r],gates[r])))-place_cost-finish_cost:-1;
        q[4]=0;
        auto co=[&](double mu){return lock(s,vf,pf,mu,n,r,h,paid);};
        auto ob=[&](double mu){
            if(last)return final_observe(s,vf,pf,mu,n,h,gates[r],max(0.,qr(h-1)-recycle_cost));
            // One more observation permits lock, another precision read, or paid reset.
            double sd=sqrt(v(r,n)-v(r,n+1)),f=max(0.,qr(h-1)-recycle_cost),ans=0;
            for(int j=0;j<5;++j){double y=mu+sd*nodes[j];
                bool block=needs_precision_block(vf,k);
                double keep=block?block_hold(s,vf,pf,y,n+1,r,h-1,paid):lock(s,vf,pf,y,n+1,r,h-1,paid);
                if(!block && h>1)keep=max(keep,lock(s,vf,pf,y,n+2,r,h-2,paid)-read_cost);
                ans+=weights[j]*max(keep,f);
            }return ans-read_cost;
        };
        q[1]=mask[1]?co(m):-1;q[0]=mask[0]?ob(m):-1;
        if(mode==1&&!last&&mask[0]&&mask[1]){
            double keep=max(q[0],q[1]);bool take_read=ob(0)>co(0)+1e-10;
            q[0]=take_read?keep:-1;q[1]=take_read?-1:keep;
        }
        if(read_cost+place_cost+finish_cost+recycle_cost==0 && mask[0]&&q[0]==0&&n==0)q[0]=1e-12;
    }
};
}
extern "C" void* tree_create(double b,double beta,double cap,double lambda,int M,const double* gates,const double* ts,const double* ss){
    Tree* t=new Tree(b,beta,cap,lambda,M,gates);t->init(ts,ss);return t;
}
extern "C" void tree_price(void* p,double rd,double pl,double rc,double fi){
    auto& t=*static_cast<Tree*>(p);t.read_cost=rd;t.place_cost=pl;t.recycle_cost=rc;t.finish_cost=fi;
    t.finals.clear();t.projected.clear();t.resets.clear();
}
extern "C" void tree_destroy(void* p){delete static_cast<Tree*>(p);}
extern "C" void tree_batch(void* ctx,int size,const double* states,const uint8_t* masks,int mode,double* values,int64_t* acts){
    auto& t=*static_cast<Tree*>(ctx);
    for(int i=0;i<size;++i){
        auto z=states+8*i;t.set_mu(z[7]);auto q=values+5*i;int n=int(z[4]),r=int(z[5]),h=int(z[6]);
        t.score(z[0],z[1],z[2],z[3],n,r,h,mode,masks+5*i,q);
        // Equal-valued legal decisions prefer acceptance, then commitment, unless
        // the exact donor-count exchange gap makes observing strictly more precise.
        int k=t.gates.size()-r;bool exchange=k>1&&(h+k-2)/(k-1)>=n+2;
        int order[]={3,exchange?0:1,exchange?1:0,2,4};int best=order[0];
        for(int a:order)if(q[a]>q[best]+1e-11)best=a;
        acts[i]=best;
    }
}

