// Single-precision network inputs, double-precision ledger and physical simulator.
#ifdef __CUDACC__
#define FN __device__ __forceinline__
#define KERNEL extern "C" __global__
#else
#include <cmath>
#include <algorithm>
using std::erf;using std::sqrt;using std::floor;using std::ceil;using std::log;
using std::fmax;using std::fmin;
#define FN inline
#endif
FN double clip4(double x){return fmin(4.,fmax(-4.,x));}
FN double var(double lam,double n){return lam/(n+lam);}
FN double gate(double mu,double variance,double a){
    double sd=sqrt(2*variance);return .5*(erf((a-mu)/sd)+erf((a+mu)/sd));
}
FN double waterf(double k,double h,double lam){
    double d=floor(h/k),e=h-k*d;return (k-e)*var(lam,d)+e*var(lam,d+1);
}
FN double minreads(int k,double vf,double pf,const double* c){
    double cap=(c[6]-vf)/c[3],lam=c[3];
    if(cap<=0||pf<c[5]-1e-12)return 1e15;
    double d=fmax(0.,floor(k/cap-lam));
    double e=(k/(d+lam)-cap)*(d+lam)*(d+lam+1);
    return k*d+fmax(0.,ceil(e-1e-10));
}
// The gate has three states: exact yes/no from rigorous intersection bounds,
// or unresolved. All unresolved cases go through the full-AND CPU integrator.
FN int describe_row(const double* z,const double* c,float* x,unsigned char* mask,double* detail){
    int M=(int)c[0],B=(int)c[1],r=(int)z[0],n=(int)z[2],h=(int)z[1],k=M-r,rem=k>1?k-1:1;
    double a=c[13+r],m=z[3],s=z[4],vf=z[5],pf=z[6],v=var(c[3],n),p=gate(m,v,a);
    double N=minreads(k,vf,pf,c),C=minreads(rem,vf+v,pf*p,c),slack=n+h-N;
    double forced=waterf(k,n+h,c[3]);
    if(k>1&&n+1>ceil((n+h)/double(k)))forced=var(c[3],n+1)+waterf(rem,fmax(0.,h-1),c[3]);
    bool obs=h>=1&&slack>=0&&(h-1>=N||vf+forced<=c[6]+2e-14);
    bool com=k>1&&h>=C,rej=n>=1&&h>=N;
    double group=k==1?gate(s+m,vf+v,c[4]):0;
    bool possible=k==1&&fmin(group,pf*p)>=c[5]-1e-11;
    bool certain=possible&&group-z[7]-(1-p)>=c[5]+1e-11;
    mask[0]=obs;mask[1]=com;mask[2]=rej;mask[3]=certain;mask[4]=1;
    double scale=c[4]+sqrt(vf+v);
    double target=(n+h)/double(k),per_slot=fmax(1e-10,(c[6]-vf)/k);
    double reserved=log(fmax(pf/c[5],1.00000001))/k;
    double indiv_cost=-log(fmax(p,1e-12));
    double feat[]={r/double(M),double(k==1),vf/c[6],s/c[4],log(fmax(pf,1e-12))/log(c[5]),
        n/(1.+n),m/a,(s+m)/scale,sqrt(v/per_slot),clip4(1-indiv_cost/reserved),h/fmax(1.,B),
        clip4(slack/(k+1)),clip4((n-target)/(1+target)),clip4((h-C)/(k+1)),clip4((h-N)/(k+1)),
        (c[6]-vf-v)/c[6],c[5],c[4]/sqrt(double(M)),double(certain),fabs(m)/c[4],fabs(s+m)/c[4],
        log(1+h/double(k)),clip4((ceil(h/double(rem))-n-1)/(1+n)),fabs(m),
        (s+m)/sqrt(fmax(.1,k-1.+v)),p,fmin(1.,(k-1)/2.),(c[6]-vf-forced)/c[6]};
    for(int i=0;i<28;i++)x[i]=float(fmin(5.,fmax(-5.,feat[i])));
    if(detail){double d[]={double(k),double(n),double(h),v,a,p,N,C,slack};for(int i=0;i<9;i++)detail[i]=d[i];}
    return possible&&!certain;
}
#ifdef __CUDACC__
KERNEL void features(int size,int stride,const double* z,const double* c,float* x,unsigned char* mask,unsigned char* uncertain){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=size)return;
    uncertain[i]=describe_row(z+i*stride,c,x+i*28,mask+i*5,nullptr);
}
KERNEL void advance(int size,int stride,double* states,const double* c,const long long* actions,const float* random,float* rewards){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=size)return;
    double* z=states+i*stride;const float* u=random+i*5;int M=int(c[0]),a=int(actions[i]);
    int r=int(z[0]),n=int(z[2]);rewards[i]=0;
    if(a==3||a==4){
        if(a==3)rewards[i]=z[10]&&fabs(z[9])<=c[13+r]&&fabs(z[8]+z[9])<=c[4];
        for(int j=0;j<stride;j++)z[j]=0;
        z[1]=c[1];z[4]=c[7];z[5]=c[8];z[6]=c[9];z[7]=c[10];z[9]=u[2];z[10]=1;
        for(int j=0;j<int(c[11]);j++){
            const double* old=c+13+M+3*j;double true_old=old[0]+sqrt(old[1])*u[3+j];
            z[8]+=true_old;z[10]=z[10]&&fabs(true_old)<=old[2];
        }
    }else if(a==0){
        double y=z[9]+sqrt(c[3])*u[0];
        z[3]+=(y-z[3])/(n+1+c[3]);z[1]--;z[2]++;
    }else{
        if(a==1){
            double v=var(c[3],n),p=gate(z[3],v,c[13+r]);
            z[4]+=z[3];z[5]+=v;z[6]*=p;z[7]+=1-p;z[8]+=z[9];z[10]=z[10]&&fabs(z[9])<=c[13+r];
            z[12+r]=z[3];z[12+M+r]=n;z[0]++;
        }
        z[9]=u[1];z[2]=0;z[3]=0;
    }
}
#else
extern "C" void cpu_features(int size,int stride,const double* z,const double* c,float* x,unsigned char* mask,unsigned char* uncertain,double* details){
    for(int i=0;i<size;i++)uncertain[i]=describe_row(z+i*stride,c,x+i*28,mask+i*5,details+i*9);
}
#endif
