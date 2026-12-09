// Compile with a C++17 compiler and the MPFR 4.2.1 and GMP libraries.
#include <cstdio>
#include <cstdlib>
#include <mpfr.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <string>
#include <vector>
#include <stdexcept>

constexpr auto D=MPFR_RNDD, U=MPFR_RNDU;
struct Number {
    mpfr_t m;
    Number(long n=0){mpfr_init2(m,128);mpfr_set_si(m,n,D);}
    Number(const Number& a):Number(){mpfr_set(m,a.m,D);}
    Number& operator=(const Number& a){mpfr_set(m,a.m,D);return *this;}
    ~Number(){mpfr_clear(m);}
};
bool operator<(const Number& a,const Number& b){return mpfr_less_p(a.m,b.m);}
struct I {
    Number l,h;
    I(long n=0):l(n),h(n){}
    I(Number a,Number b):l(a),h(b){assert(!(h<l));}
};
I operator+(const I&a,const I&b){I r;mpfr_add(r.l.m,a.l.m,b.l.m,D);mpfr_add(r.h.m,a.h.m,b.h.m,U);return r;}
I operator-(const I&a,const I&b){I r;mpfr_sub(r.l.m,a.l.m,b.h.m,D);mpfr_sub(r.h.m,a.h.m,b.l.m,U);return r;}
I operator*(const I&a,const I&b){
    I r;mpfr_set_inf(r.l.m,1);mpfr_set_inf(r.h.m,-1);Number tmp;
    for(auto x:{&a.l,&a.h}) for(auto y:{&b.l,&b.h}){
        mpfr_mul(tmp.m,x->m,y->m,D);r.l=std::min(r.l,tmp);
        mpfr_mul(tmp.m,x->m,y->m,U);r.h=std::max(r.h,tmp);
    }
    return r;
}
I operator/(const I&a,const I&b){
    assert(Number(0)<b.l);I recip;
    mpfr_ui_div(recip.l.m,1,b.h.m,D);mpfr_ui_div(recip.h.m,1,b.l.m,U);return a*recip;
}
I root(const I&a){I r;assert(!(a.l<Number(0)));mpfr_sqrt(r.l.m,a.l.m,D);mpfr_sqrt(r.h.m,a.h.m,U);return r;}
I expi(const I&a){I r;mpfr_exp(r.l.m,a.l.m,D);mpfr_exp(r.h.m,a.h.m,U);return r;}
I erfi(const I&a){I r;mpfr_erf(r.l.m,a.l.m,D);mpfr_erf(r.h.m,a.h.m,U);return r;}
I pi(){I r;mpfr_const_pi(r.l.m,D);mpfr_const_pi(r.h.m,U);return r;}
I pos(const I&a){return {std::max(Number(),a.l),std::max(Number(),a.h)};}
I abs_range(const I&a){auto neg=I(0)-a;return {std::max({Number(),a.l,neg.l}),std::max(a.h,neg.h)};}
I point(const Number&x){return {x,x};}
I frac(long n,long d){return I(n)/I(d);}
const I one(1),b=frac(4,5),beta=frac(9,10),w=frac(11,200),rho=frac(1,125);
const I s1=frac(314485451,1000000000),s2=frac(1,1000);
const I v=s1*s1/(one+s1*s1), v2=s1*s1/(I(2)+s1*s1), vz=s2*s2/(one+s2*s2);
const I last_sd=root(one-vz), obs_sd=root(v-v2), sqrt2=root(I(2)), phi0=one/root(I(2)*pi());
I cdf(const I&x){return (one+erfi(x/sqrt2))/I(2);}
I mass_at(const I&x,const I&sd){return cdf((b-x)/sd)-cdf((I(0)-b-x)/sd);}
I mass(const I&x,const I&sd){
    auto d=abs_range(x);
    return {mass_at(point(d.h),sd).l,mass_at(point(d.l),sd).h};
}
I density(const I&x,const I&sd){
    auto d=abs_range(x)/sd;return phi0/sd*expi((I(0)-d*d)/I(2));
}
// A simultaneous bound on |Y - posterior_mean_n| for n>=1 costs only
// sum_n 2 exp(-n rho^2/(2 sigma2^2)). It holds at arbitrary stopping times.
const I u=expi((I(0)-rho*rho)/(I(2)*s2*s2)), fail=I(2)*u/(one-u);
const I indiv=I(4)*cdf(I(-3)/root(v));  // union of the two individual gate failures.
constexpr int N=320;
std::vector<I> normal_bins,noise_z;
struct Strip{I t,width,mass;};
struct Commit {
    bool lower;
    std::vector<Strip> strips;
    Commit(I var,bool low):lower(low){
        I sd=root(low?var+vz:var), goal=low?beta+indiv:beta;
        // Bisection on exactly representable dyadics, with strict interval decisions.
        long l=0,h=1L<<24;
        assert(goal.h<mass_at(I(0),sd).l && mass_at(I(1),sd).h<goal.l);
        while(h-l>1){long m=(l+h)/2;auto z=mass_at(frac(m,1L<<24),sd);
            if(goal.h<z.l)l=m;else if(z.h<goal.l)h=m;else throw std::runtime_error("ambiguous radius");
        }
        I rad=low?frac(l,1L<<24):frac(h,1L<<24)+rho;
        for(int j=0;j<N;j++){
            auto a=rad*frac(2*j-N,N),b0=rad*frac(2*j+2-N,N);
            I t(a.l,b0.h), g=mass(t,sd);
            strips.push_back({t,rad*frac(2,N),low?pos(g-indiv):g});
        }
    }
    I operator()(const I&x)const{
        if(lower && Number(3)<abs_range(x).h)return I(0);
        I total(0);
        for(const auto& strip:strips){
            I y=strip.t-x;
            if(lower && Number(3)<abs_range(y).h)continue;
            total=total+density(y,lower?last_sd:one)*strip.mass*strip.width;
        }
        // Lower integrates the net payoff of one second-sensor read and accept/abort.
        // Upper integrates the true-y gated joint reward and allows failure event fail.
        return pos(total+(lower?I(0):fail)-w);
    }
};
template<class F>I expectation(const I&m,const I&sd,F f,bool upper){
    I sum(0);
    for(int i=0;i<N;i++)sum=sum+normal_bins[i]*f(m+sd*noise_z[i]);
    return sum+(upper?I(2)*cdf(I(-9)):I(0));
}
I maximum(I x,I y){return {std::max(x.l,y.l),std::max(x.h,y.h)};}
std::string decimal(const Number&x,bool up){
    char out[256];mpfr_snprintf(out,sizeof out,up?"%.45RUf":"%.45RDf",x.m);return out;
}
// Enclose the printed endpoints in extended precision before subtracting.
std::string serialized_gap(const std::string& lower,const std::string& upper){
    mpfr_t a,b;
    mpfr_init2(a,256);mpfr_init2(b,256);
    if(mpfr_set_str(a,lower.c_str(),10,D)||mpfr_set_str(b,upper.c_str(),10,U))
        throw std::runtime_error("invalid endpoint");
    mpfr_sub(a,a,b,D);
    char out[256];mpfr_snprintf(out,sizeof out,"%.45RDf",a);
    mpfr_clear(a);mpfr_clear(b);
    return out;
}
std::string hex_exact(const Number& x){
    char out[160];mpfr_snprintf(out,sizeof out,"%.32RNa",x.m);
    return out;
}
// The native MPFR radix-16 representation carries all significand bits.
std::string base16(const Number& x){
    char* buffer=nullptr;
    size_t length=0;
    FILE* stream=open_memstream(&buffer,&length);
    if(!stream)throw std::runtime_error("open_memstream");
    if(!mpfr_out_str(stream,16,0,x.m,MPFR_RNDN)||std::fclose(stream))
        throw std::runtime_error("mpfr_out_str");
    std::string text(buffer,length);
    std::free(buffer);
    return text;
}
int main(){
    if(std::string(mpfr_get_version())!="4.2.1")return 2;
    assert(vz.h<v.l && v2.h<v.l && mass_at(I(0),one).h<beta.l);
    for(int j=0;j<N;j++){
        I l=frac(18*j-9*N,N),h=frac(18*j+18-9*N,N);
        normal_bins.push_back(cdf(h)-cdf(l));noise_z.emplace_back(l.l,h.h);
    }
    Commit c1l(v,true), c1h(v,false), c2l(v2,true), c2h(v2,false);
    I rootobs=expectation(I(0),root(one-v),c1l,false)-w;
    auto assess=[&](I x,bool inner){
        if(inner) return std::array<I,2>{expectation(x,obs_sd,c2l,false)-w,c1h(x)};
        // After the first further read the policy may commit, abort, or pay for
        // one more read and then be given the exact first truth X. With known X,
        // a fresh unmeasured final part still needs at least one paid read.
        auto future=[&](I z){
            auto known=[](I value){return pos(mass(value,one)-w);};
            return maximum(c2h(z),expectation(z,root(v2),known,true)-w);
        };
        return std::array<I,2>{c1l(x),expectation(x,obs_sd,future,true)-w};
    };
    assert(Number(0)<rootobs.l);
    std::cout<<"{\n  \"mpfr\": \"4.2.1\", \"precision_bits\": 128, \"bins\": "<<N
             <<", \"inputs\":{\"a1\":6,\"a2\":6,\"b\":\"4/5\",\"beta\":\"9/10\",\"tau1\":1,\"tau2\":1,\"sigma1\":\"314485451/1000000000\",\"sigma2\":\"1/1000\",\"w_read\":\"11/200\",\"w_rec\":1},\n"
             <<"  \"REJ_UB\": \"0\", \"root_COM\": \"0\", \"root_ACC_payoff_bound\": \"0\", \"root_OBS_LB\": \""<<decimal(rootobs.l,false)
             <<"\", \"root_OBS_UB\": \"0.945\", \"uniform_deviation_probability_UB\": \""<<decimal(fail.h,true)<<"\",\n  \"root_OBS_LB_mpfr_hex\":\""<<hex_exact(rootobs.l)<<"\", \"uniform_deviation_probability_UB_mpfr_hex\":\""<<hex_exact(fail.h)<<"\",\n  \"regions\": [\n";
    for(int j=0;j<4;j++){
        bool inner=j<2;I center=inner?I(0):frac(9,5), e=j%2?frac(1,1000):I(0);
        I x((center-e).l,(center+e).h);auto [winner,loser]=assess(x,inner);
        const auto alternative=pos(loser);auto gap=winner-alternative;assert(Number(0)<gap.l && Number(0)<winner.l);
        const auto lower=decimal(winner.l,false), upper=decimal(alternative.h,true);
        const auto safe_gap=serialized_gap(lower,upper);
        std::cout<<"    {\"center\":\""<<(inner?"0":"9/5")<<"\",\"epsilon\":\""<<(j%2?"1/1000":"0")
                 <<"\",\"winner\":\""<<(inner?"OBS":"COM")<<"\",\"winner_LB\":\""<<lower
                 <<"\",\"winner_UB\":\""<<(inner?"0.945":"1")<<"\",\"competitor_LB\":\""<<(inner?"0":"-0.055")
                 <<"\",\"competitor_UB\":\""<<upper<<"\",\"gap_over_all_alternatives_LB\":\""<<safe_gap<<"\",\"winner_LB_mpfr_hex\":\""<<hex_exact(winner.l)<<"\",\"competitor_UB_mpfr_hex\":\""<<hex_exact(alternative.h)<<"\",\"winner_LB_mpfr_base16\":\""<<base16(winner.l)<<"\",\"competitor_UB_mpfr_base16\":\""<<base16(alternative.h)<<"\",\"gap_LB\":\""<<safe_gap<<"\"}"<<(j==3?"\n":",\n");
    }
    std::cout<<"  ], \"reachability\":\"First observed posterior mean is N(0,1-v1), with strictly positive variance and density on both certified open intervals.\"\n}\n";
}

