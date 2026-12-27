// Finite rollout policy menu in normalized physical units. Each entry stores
// qualified reward and expected action counts. No cache contains a live price.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>
using std::min; using std::max;
namespace {
constexpr double beta=.85, b=1.5, a=2, sd2=.25;
constexpr double nodes[]={-2.85697001387,-1.35562617997,0,1.35562617997,2.85697001387};
constexpr double gh[]={.0112574113277,.222075922006,.533333333333,.222075922006,.0112574113277};
std::array<double,4> tau{1,1,1,1},sigma{.5,.5,.5,.5};
bool homogeneous=true;
unsigned revision=0;
double prior(int r){return tau[r]*tau[r];}
double v(int r,int n){
 if(homogeneous)return 1./(4*n+1);
 const double s2=sigma[r]*sigma[r];return s2/(n+s2/prior(r));
}
double cdf(double x){
 static const auto t=[](){std::array<double,8193> a{};for(int i=0;i<=8192;++i)a[i]=.5*std::erfc(-i/(1024.*std::sqrt(2.)));return a;}();
 double u=min(8191.999,std::abs(x)*1024);int j=(int)u;
 double y=t[j]+(u-j)*(t[j+1]-t[j]);return x<0?1-y:y;
}
double pwin(double m,double sd,double l,double u){
 if(l>=u)return 0.;
 if(sd<1e-8)return (m>=l&&m<=u);
 return cdf((u-m)/sd)-cdf((l-m)/sd);
}
double gate(double m,double variance,double radius){return pwin(m,sqrt(variance),-radius,radius);}
double halfwidth(double variance,double radius,double target){
 if(target>=1 || gate(0,variance,radius)<target)return 0;
 double lo=0,hi=radius;
 for(int i=0;i<12;++i){double x=(lo+hi)*.5;if(gate(x,variance,radius)>=target)lo=x;else hi=x;}
 return lo;
}
struct Plan{int budget;float q,rd,pl,rc,fin;};
using Menu=std::vector<Plan>;
std::unordered_map<uint64_t,Menu> memo;
const Menu& suffix_menu(double s,double vf,double pf,int k){
 // Canonical representatives eliminate evaluation-order and test-batch dependence.
 int si=min(160,int(std::abs(s)*16+.5)),vi=min(160,int(vf*64+.5));
 int pi=min(100,max(0,int((1-pf)*256+.5)));
 uint64_t key=((si*161+vi)*101+pi)*4+k-1;
 if(auto it=memo.find(key);it!=memo.end())return it->second;
 if(memo.size()>30000)memo.clear();
 auto& menu=memo[key];s=si/16.;vf=vi/64.;pf=1-pi/256.;
 if(pf<beta||vf>1.10)return menu;
 // Fixed precision for early candidates, independent optional paid last-slot retries.
 for(int t:{0,1,2,3,5,8}){if(k==1 && t!=0)continue;
  int e=k-1, r=4-k;double spread=0, prefix=1, early_reads=0, early_places=0, varsum=0, prefix_gate=pf;
  if(homogeneous){
double var=v(r,t),ps=1;spread=0;
  if(e){
   // Future centered gate and approximate retained posterior distribution.
   double rad=halfwidth(var,a,std::pow(beta/pf,1./k));
   double sd=sqrt(1-var);
   ps=pwin(0,sd,-rad,rad);if(ps<1e-6)continue;
   double z=sd>0?rad/sd:8;
   spread=sqrt(max(0.,e*(1-var)*(1-2*z*.398942280401433*exp(-z*z/2)/ps)));
  }
  prefix=std::pow(ps,e);double reached=0;
  for(int j=0;j<e;j++)reached+=std::pow(ps,j);
  // Early gate failures abort. Only successful early candidates are transferred.
  early_reads=t*reached;early_places=ps*reached;varsum=e*var;prefix_gate=pf*std::pow(gate(0,var,a),e);

  }else{
  for(int j=r;j<3;++j){
   const double var=v(j,t),rad=halfwidth(var,a,std::pow(beta/pf,1./k)),mv=prior(j)-var,sd=sqrt(mv);
   const double ps=pwin(0,sd,-rad,rad);
   early_reads+=t*prefix;prefix*=ps;early_places+=prefix;
   if(ps<1e-6){prefix=0;break;}
   const double z=sd>0?rad/sd:8.;
   spread+=mv*(1-2*z*.398942280401433*exp(-z*z/2)/ps);
   varsum+=var;prefix_gate*=gate(0,var,a);
  }
  if(prefix==0)continue;
  spread=sqrt(max(0.,spread));
  }
  for(int l:{0,1,2,3,5,8,12}){
   double final_var=v(3,l),priort=prefix_gate;
   double rg=halfwidth(vf+varsum+final_var,b,beta/max(beta,priort));
   double ri=halfwidth(final_var,a,beta/max(beta,priort));
   if(rg<=0||ri<=0)continue;
   std::array<Plan,3> plans{};int ix=0;
   for(int attempts:{1,2,4}){
    double pass=0,tries=0,reps=0;
    for(int j=0;j<5;j++){
     double fixed=s+nodes[j]*spread;
     double hit=pwin(0,sqrt(prior(3)-final_var),max(-ri,-fixed-rg),min(ri,-fixed+rg));
     double survive=1;
     for(int q=0;q<attempts;q++){tries+=gh[j]*survive;pass+=gh[j]*survive*hit;survive*=1-hit;if(q+1<attempts)reps+=gh[j]*survive;}
    }
    double acc=prefix*pass;
    plans[ix++]={t*e+l*attempts,float(acc*(1+beta)/2),float(early_reads+prefix*l*tries),float(early_places+acc),float(prefix*reps),float(acc)};
    if(l==0)break;
   }
   for(int j=0;j<ix;j++)menu.push_back(plans[j]);
  }
 }
 return menu;
}
double suffix(double s,double vf,double pf,int k,int h,const double*w){
 if(h<0||pf<beta)return 0;
 // Exact lookup at the same canonical geometric state, budget, and four prices.
 struct Cache{unsigned rev=0;uint64_t key=0;std::array<double,4> w{};double val=0;};
 static std::array<Cache,262144> cache;
 int si=min(160,int(std::abs(s)*16+.5)),vi=min(160,int(vf*64+.5));
 int pi=min(100,max(0,int((1-pf)*256+.5)));
 uint64_t key=1+uint64_t(((si*161+vi)*101+pi)*4+k-1)*65+h;
 Cache& row=cache[((key*11400714819323198485ULL)>>46)];
 if(row.rev==revision&&key==row.key&&std::equal(row.w.begin(),row.w.end(),w))return row.val;
 double best=0;
 for(auto p:suffix_menu(s,vf,pf,k))if(p.budget<=h)
   best=max(best,p.q-p.rd*w[0]-p.pl*w[1]-p.rc*w[2]-p.fin*w[3]);
 row.rev=revision;row.key=key;std::copy(w,w+4,row.w.begin());row.val=best;
 return best;
}
double last_proxy(double s,double vf,double pf,double m,int n){
 double pv=gate(m,v(3,n),a)*pf,pg=gate(s+m,vf+v(3,n),b);
 double surrogate=std::min(pv,pg);return surrogate>=beta?surrogate:0.;
}
void score(const double*z,const unsigned char*mask,const double*w,double*q){
 double s=z[4],vf=z[5],pf=z[6],m=z[3];int n=z[2],k=4-int(z[0]),h=z[1];
 auto lock=[&](double x,int nn,int hh){
   if(k==1){double a=last_proxy(s,vf,pf,x,nn);return a>0?a-w[1]-w[3]:-1.;}
   return suffix(s+x,vf+v(4-k,nn),pf*gate(x,v(4-k,nn),2),k-1,hh,w)-w[1];
 };
 auto replace=[&](int hh){return suffix(s,vf,pf,k,hh,w)-w[2];};
 q[0]=q[1]=q[2]=q[3]=-1e9;q[4]=0.;
 if(mask[1])q[1]=lock(m,n,h);
 if(mask[2])q[2]=replace(h);
 if(mask[3])q[3]=last_proxy(s,vf,pf,m,n)-w[1]-w[3]; // exact physical ACC replaces this field before selection
 if(mask[0]){
   // First paid observation. Conditional continuation may abort, recycle,
   // lock immediately, or precommit to a physical block of additional reads.
   double sum=0,reset=max(0.,replace(h-1));double sd=sqrt(v(4-k,n)-v(4-k,n+1));
   for(int j=0;j<5;j++){
     double x=m+sd*nodes[j];double val=max(reset,lock(x,n+1,h-1));
     for(int extra:{1,2,4}){
       if(extra>=h)continue;double ev=0,vol=sqrt(v(4-k,n+1)-v(4-k,n+1+extra));
       double rec=max(0.,replace(h-1-extra));
       for(int t=0;t<5;t++)ev+=gh[t]*max(rec,lock(x+vol*nodes[t],n+1+extra,h-1-extra));
       val=max(val,ev-extra*w[0]);
     }
     sum+=gh[j]*val;
   }q[0]=sum-w[0];
 }
}
}
extern "C" void tree_values(int N,const double*z,const unsigned char*mask,const double*w,double*q){
 for(int i=0;i<N;i++)score(z+i*8,mask+i*5,w+i*4,q+i*5);
}


extern "C" void tree_geometry(const double* t,const double* s){
 homogeneous=true;
 for(int r=0;r<4;r++){tau[r]=t[r];sigma[r]=s[r];homogeneous&=(t[r]==1 && s[r]==.5);}
 ++revision;memo.clear();
}
