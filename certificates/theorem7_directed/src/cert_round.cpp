// MPFR 4.x public C ABI on x86_64 Ubuntu. Verify rational grid inputs without
// a build-time dependency on the optional MPFR development-header package.
#include <algorithm>
extern "C" {
struct mp {long precision;int sign;long exponent;unsigned long* limbs;};
void mpfr_init2(mp*,long);void mpfr_clear(mp*);int mpfr_set_si(mp*,long,int);
int mpfr_div_ui(mp*,const mp*,unsigned long,int);int mpfr_mul_ui(mp*,const mp*,unsigned long,int);
int mpfr_sqrt(mp*,const mp*,int);int mpfr_div(mp*,const mp*,const mp*,int);
int mpfr_erf(mp*,const mp*,int);int mpfr_add(mp*,const mp*,const mp*,int);
double mpfr_get_d(const mp*,int);const char* mpfr_get_version();
}
struct Number{mp m;Number(){mpfr_init2(&m,128);}~Number(){mpfr_clear(&m);}};
extern "C" double folded_upper(long a,long y,long den,long num_v,long den_v){
 // Inputs a/den, y/den, num_v/den_v. RNDU=2, RNDD=3.
 Number lo,hi,p,q;mpfr_set_si(&lo.m,2*num_v,0);mpfr_set_si(&hi.m,2*num_v,0);
 mpfr_div_ui(&lo.m,&lo.m,den_v,3);mpfr_div_ui(&hi.m,&hi.m,den_v,2);
 mpfr_sqrt(&lo.m,&lo.m,3);mpfr_sqrt(&hi.m,&hi.m,2);
 auto eval=[&](mp* dst,long n){
   mpfr_set_si(dst,n,0);mpfr_div_ui(dst,dst,den,2);
   mpfr_div(dst,dst,n>=0?&lo.m:&hi.m,2);mpfr_erf(dst,dst,2);
 };
 eval(&p.m,a-y);eval(&q.m,a+y);
 mpfr_add(&p.m,&p.m,&q.m,2);mpfr_div_ui(&p.m,&p.m,2,2);
 return std::min(1.,mpfr_get_d(&p.m,2));
}
