#include <algorithm>
#include <cmath>
#include <cfenv>
#include <cstdlib>
#pragma STDC FENV_ACCESS ON
#include <map>
#include <numeric>
#include <vector>
#include <cstdint>
using std::vector;
struct Solver{
 int B,G,P,stride;const double* term,*gate,*cost;
 std::map<vector<int>,vector<double>> memo;
 std::map<vector<int>,int> id;
 vector<vector<std::pair<int,double>>> law;
 vector<int> bins;
 Solver(int b,int g,int p,const double* mass,const double* tm,const double* ga,const double*w):
 B(b),G(g),P(p),stride(((g+7)/8)*8),term(tm),gate(ga),cost(w),law((b+1)*g),bins((p+1)*(b+1)*g){
  for(int n=0;n<=B;n++)for(int y=0;y<G;y++)for(int j=0;j<G;j++){
   double x=mass[(n*G+y)*G+j];if(x>0)law[n*G+y].push_back({j,x});
  }
  for(int p0=0;p0<=P;p0++)for(int n=0;n<=B;n++)for(int d=0;d<G;d++){
   double fac=gate[n*G+d];int up=fac==1?p0:std::min(p0,int(std::ceil(std::nextafter(p0*fac,INFINITY))));
   bins[(p0*(B+1)+n)*G+d]=up;
  }
 }
 const vector<double>& solve(vector<int> pre,int pf){
  std::sort(pre.begin(),pre.end());int r=pre.size(),lim=B-std::accumulate(pre.begin(),pre.end(),0);
  auto key=pre;key.push_back(pf);
  if(auto it=memo.find(key);it!=memo.end())return it->second;
  auto& fresh=memo[key];fresh.resize((lim+1)*G);
  if(20*pf<17*P)return fresh;
  double vf=0;for(auto n:pre)vf+=1./(4*n+1);
  if(vf>1.10)return fresh;
  vector<const vector<double>*> child((lim+1)*G,nullptr);
  if(r<3)for(int n=0;n<=lim;n++){
   auto seq=pre;seq.push_back(n);
   for(int d=0;d<G;d++)child[n*G+d]=&solve(seq,bins[(pf*(B+1)+n)*G+d]);
  }
  int tid=r==3?id.at(pre):0;size_t page=G*stride;
  vector<double> prev((lim+1)*page),cur(prev.size()),obs(stride);
  for(int h=0;h<=lim;h++){
   double* fr=&fresh[h*G];
   for(int n=0;n<=lim-h;n++){
    for(int y=0;y<G;y++){
     auto commit=[&](int d){
      if(r!=3)return (*child[n*G+d])[h*G+y]-cost[1];
      double factor=gate[n*G+d];
      double individual=std::min(1.,std::nextafter((double(pf)/P)*factor,INFINITY));
      double ub=std::min(term[(tid*(B+1)+n)*G+y],individual);
      return ub>=.85?ub-cost[3]:0.;
     };
     double* dest=cur.data()+n*page+y*stride;
     if(!n){
      double ob=-cost[0];if(h)for(auto [j,p]:law[y])ob+=p*prev[page+j*stride+y];
      fr[y]=dest[y]=std::max({0.,ob,commit(0)});continue;
     }
     std::fill(obs.begin(),obs.end(),-cost[0]);
     if(h)for(auto [j,p]:law[n*G+y]){
      const double* src=prev.data()+(n+1)*page+j*stride;
      for(int f=0;f<G;f++)obs[f]+=p*src[f];
     }
     for(int f=0;f<G;f++){
      int dist=std::max(0,std::abs(f-y)-1);
      dest[f]=std::max({0.,obs[f],commit(dist),fr[f]-cost[2]});
     }
    }
    // Before integration, majorize over larger radii independently for each
    // actual locked-radius cell. This restores stochastic-order validity.
    if(n)for(int y=G-2;y>=0;y--){
     auto dest=cur.data()+n*page+y*stride;
     for(int f=0;f<G;f++)dest[f]=std::max(dest[f],dest[stride+f]);
    }
   }prev.swap(cur);
  }
  return fresh;
 }
};
extern "C" double tight(int B,int G,int P,const double* mass,const double* term,const double* gate,const int* seq,int N,const double* cost){
 int previous=std::fegetround();if(std::fesetround(FE_UPWARD)!=0)std::abort();
 Solver dp(B,G,P,mass,term,gate,cost);for(int i=0;i<N;i++)dp.id[{seq[3*i],seq[3*i+1],seq[3*i+2]}]=i;
 double value=dp.solve({},P)[B*G];if(std::fesetround(previous)!=0)std::abort();return value;
}

