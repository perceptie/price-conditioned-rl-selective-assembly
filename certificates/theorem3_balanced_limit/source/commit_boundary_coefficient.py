"""Rational enclosure of a two-surplus asymptotic one-read coefficient.

Fixed theta=1/2, lambda=1/4, D=0; mean is in noise-standard-deviation units.
All early absorption and paid restart branches remain in the limiting proxy.
This is not a finite-budget action certificate or an unrestricted read optimum.
"""
from argparse import ArgumentParser
from datetime import datetime, timezone
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys

ROOT=Path(__file__).resolve().parent
DEP=ROOT/"source_snapshot" if (ROOT/"source_snapshot").is_dir() else ROOT
sys.path.insert(0,str(DEP))
from quality_risk import Bounds as B,encode,normal_interval,pi_bounds,sqrt_bounds

DEN=10**14
def iv(x):return x if isinstance(x,B) else B(F(x),F(x))
def out(x):
    x=iv(x)
    return B(F(x.lower.numerator*DEN//x.lower.denominator,DEN),
        F(-((-x.upper.numerator*DEN)//x.upper.denominator),DEN))
def add(a,b):
    a,b=iv(a),iv(b);return out(B(a.lower+b.lower,a.upper+b.upper))
def neg(a):
    a=iv(a);return B(-a.upper,-a.lower)
def sub(a,b):return add(a,neg(b))
def mul(a,b):
    a,b=iv(a),iv(b);v=(a.lower*b.lower,a.lower*b.upper,a.upper*b.lower,a.upper*b.upper)
    return out(B(min(v),max(v)))
def div(a,b):
    b=iv(b)
    if b.lower<=0<=b.upper:raise ValueError("Interval divisor contains zero")
    return mul(a,B(min(1/b.lower,1/b.upper),max(1/b.lower,1/b.upper)))

@lru_cache(None)
def exp_negative(x):
    if x<0:raise ValueError("Nonnegative exact exponent required")
    k=0
    while x>1:x/=2;k+=1
    total=term=F(1);n=0
    while True:
        next_term=term*x/(n+1)
        if next_term<F(1,10**25):
            other=total+(-1 if (n+1)%2 else 1)*next_term
            result=out(B(min(total,other),max(total,other)));break
        n+=1;term=next_term;total+=(-1 if n%2 else 1)*term
    for _ in range(k):result=mul(result,result)
    return B(max(F(0),result.lower),result.upper)

@lru_cache(None)
def point_pdf(x,v=F(1)):
    if v<=0:raise ValueError("Positive variance required")
    e=exp_negative(x*x/(2*v));p=pi_bounds()
    norm=B(sqrt_bounds(2*p.lower*v,10**20).lower,sqrt_bounds(2*p.upper*v,10**20).upper)
    return div(e,norm)

def pdf(x,v=F(1)):
    x=iv(x);mx=max(abs(x.lower),abs(x.upper))
    mn=F(0) if x.lower<=0<=x.upper else min(abs(x.lower),abs(x.upper))
    return B(point_pdf(mx,v).lower,point_pdf(mn,v).upper)

def band(x,v,h):
    x,h=iv(x),iv(h)
    if h.lower<0:raise ValueError("Nonnegative radius required")
    mx=max(abs(x.lower),abs(x.upper))
    mn=F(0) if x.lower<=0<=x.upper else min(abs(x.lower),abs(x.upper))
    lo=normal_interval(mx,v,-h.lower,h.lower).lower
    hi=normal_interval(mn,v,-h.upper,h.upper).upper
    return B(lo,hi)

def integrate(f,left,right,cells):
    if right<left:raise ValueError("Reversed integration interval")
    h=(right-left)/cells;total=iv(0)
    for i in range(cells):
        z=B(left+i*h,left+(i+1)*h)
        total=add(total,mul(h,f(z)))
    return total

def threshold(f):
    """Bracket the unique positive root using separately certified signs."""
    if f(F(0)).lower<=0 or f(F(8)).upper>=0:
        raise ArithmeticError("Positive simple threshold was not bracketed")
    lo,hi=F(0),F(8)
    for _ in range(32):
        mid=(lo+hi)/2
        if f(mid).lower>0:lo=mid
        else:hi=mid
    lower=lo
    lo,hi=F(0),F(8)
    for _ in range(32):
        mid=(lo+hi)/2
        if f(mid).upper<0:hi=mid
        else:lo=mid
    if lower>hi:raise ArithmeticError("Inconsistent root signs")
    return B(lower,hi)

def primitive(x):
    # T(x)=x Phi(x)+phi(x), used only for positive endpoint intervals.
    from quality_risk import normal_cdf
    x=iv(x)
    if x.lower<0:raise ValueError("Positive primitive endpoints required")
    cdf=B(normal_cdf(x.lower,F(1)).lower,normal_cdf(x.upper,F(1)).upper)
    return add(mul(x,cdf),pdf(x))

def union_two(a,b):
    return sub(add(mul(4,a),mul(2,b)),mul(2,sub(primitive(add(a,b)),primitive(sub(b,a)))))

def masses_and_direction(cells):
    if type(cells) is not int or cells<20:raise ValueError("Integer cells>=20 required")
    a=sqrt_bounds(F(1,2),10**10);b=sqrt_bounds(F(3,2),10**10);c=sqrt_bounds(F(5,2),10**10)
    u0=mul(2,a);u1=union_two(a,b)
    ua=sub(2,mul(2,band(a,F(1),b)))
    us=mul(2,sub(pdf(sub(b,a)),pdf(add(b,a))))
    mu0=div(-2,a);mu1=add(neg(div(ua,a)),us)
    end=F(8)
    def j(z):return mul(2,mul(band(z,F(1),a),band(z,F(1),c)))
    def jdot(z):
        za,pa=sub(z,a),add(z,a);zc,pc=sub(z,c),add(z,c)
        da=sub(mul(sub(za,div(1,a)),pdf(za)),mul(add(pa,div(1,a)),pdf(pa)))
        dc=sub(mul(add(zc,div(1,c)),pdf(zc)),mul(sub(pc,div(1,c)),pdf(pc)))
        return mul(2,add(mul(da,band(z,F(1),c)),mul(band(z,F(1),a),dc)))
    # Boundary b is irrational: the omitted interval [b.lower,b.upper]
    # is bounded separately by width times a whole-cell enclosure.
    jb=integrate(j,b.upper,end,cells)
    db=integrate(jdot,b.upper,end,cells)
    strip=B(b.lower,b.upper)
    jb=add(jb,B(F(0),mul(b.upper-b.lower,j(strip)).upper))
    strip_d=mul(b.upper-b.lower,jdot(strip))
    db=add(db,B(min(F(0),strip_d.lower),max(F(0),strip_d.upper)))
    from quality_risk import normal_cdf
    qa=normal_cdf(a.upper-end,F(1)).upper
    qc=normal_cdf(c.upper-end,F(1)).upper
    jb=add(jb,B(F(0),4*a.upper*qa))
    tail_d=4*(point_pdf(end-a.upper).upper+(2*a.upper+1/a.lower)*qa+
        point_pdf(end-c.upper).upper+(2*c.upper+1/c.lower)*qc)
    db=add(db,B(-tail_d,tail_d))
    u2=sub(add(sub(u1,mul(2,b)),union_two(b,c)),jb)
    idot=sub(div(mul(2,band(c,F(1),b)),c),mul(2,sub(pdf(sub(c,b)),pdf(add(c,b)))))
    mu2=sub(sub(add(mu1,div(2,c)),idot),db)
    return {"radii":(a,b,c),"mass":(u0,u1,u2),"direction":(mu0,mu1,mu2),
        "union_overlap_integral":jb,"union_overlap_direction_integral":db,
        "derivative_tail_absolute_upper":tail_d}

def validate(mean,cells):
    if not isinstance(mean,F):raise TypeError("Exact normalized mean required")
    if abs(mean)>=4:raise ValueError("Mean must remain in the physical individual interior")
    if type(cells) is not int or cells<20:raise ValueError("Integer cells>=20 required")

def _coefficient_from_masses(mean,cells,d):
    validate(mean,cells)
    u0,u1,u2=d["mass"];mu0,mu1,mu2=d["direction"]
    eta,v1,v2=F(4),F(4,5),F(4,9)
    noise=eta-v1;t=v1-v2;rho=pdf(mean,eta);f0=mul(u0,rho)
    h1=threshold(lambda h:sub(mul(u1,pdf(h,v1)),f0))
    h2=threshold(lambda h:sub(mul(u2,pdf(h,v2)),f0))
    alpha1=band(mean,noise,h1)
    w1first=mul(rho,band(v1/eta*mean,v1*noise/eta,h1))
    f1=add(f0,sub(mul(u1,w1first),mul(f0,alpha1)))
    def keep(z):
        return add(f0,sub(mul(mul(u2,pdf(z,v1)),band(mul(v2/v1,z),v2*t/v1,h2)),
            mul(f0,band(z,t,h2))))
    ho=threshold(lambda z:sub(keep(z),f1))
    alpha=band(mean,noise,ho);outside=sub(1,alpha)
    def symmetric_density(z):return add(pdf(sub(z,mean),noise),pdf(add(z,mean),noise))
    def f_inner0(z):return mul(symmetric_density(z),sub(1,band(z,t,h2)))
    def f_inner2(z):return mul(mul(symmetric_density(z),pdf(z,v1)),band(mul(v2/v1,z),v2*t/v1,h2))
    def positive_integral(f):
        result=integrate(f,F(0),ho.lower,cells)
        extra=mul(ho.upper-ho.lower,f(ho))
        return add(result,B(F(0),max(F(0),extra.upper)))
    g0=mul(rho,add(mul(outside,sub(1,alpha1)),positive_integral(f_inner0)))
    g1=mul(outside,w1first);g2=positive_integral(f_inner2)
    k=add(add(mul(g0,mu0),mul(g1,mu1)),mul(g2,mu2))
    status="POSITIVE_ONE_READ_COEFFICIENT_CERTIFIED" if k.lower>0 else (
        "NEGATIVE_ONE_READ_COEFFICIENT_CERTIFIED" if k.upper<0 else "UNRESOLVED")
    return {"status":status,"mean_over_sigma":mean,"theta":F(1,2),"lambda":F(1,4),"D":0,
        "coefficient_enclosure":k,"mass_data":d,"sensitivities":(g0,g1,g2),
        "first_screen_threshold":h1,"terminal_screen_threshold":h2,"outer_screen_threshold":ho,
        "F1_enclosure":f1,"cells_per_integral":cells,
        "scope":"S^2*(read once then commit with optimal last control minus immediate commit with optimal last control). Not a finite-S gap; negative coefficient does not delete unrestricted observe-first. Same centered independent full-AND statistical contract, with m/sigma fixed in its individual interior."}

def coefficient(mean,cells=1000):
    validate(mean,cells)
    return _coefficient_from_masses(mean,cells,masses_and_direction(cells))

def main():
    p=ArgumentParser(description=__doc__);p.add_argument("--cells",type=int,default=1000)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    names=("commit_boundary_coefficient.py","test_commit_boundary_coefficient.py","quality_risk.py")
    paths={n:(Path(__file__).resolve() if n==names[0] else DEP/n) for n in names}
    sources={n:path.read_bytes() for n,path in paths.items()}
    if a.output.exists():raise FileExistsError(a.output)
    d=masses_and_direction(a.cells);cases=[_coefficient_from_masses(m,a.cells,d) for m in (F(0),F(3))]
    a.output.mkdir(parents=True,exist_ok=False);snap=a.output/"source_snapshot";snap.mkdir()
    for n,data in sources.items():(snap/n).write_bytes(data)
    if any(path.read_bytes()!=sources[n] for n,path in paths.items()):raise RuntimeError("Source changed during calculation")
    report={"created_utc":datetime.now(timezone.utc).isoformat(),"cases":cases,"source_sha256":{n:sha256(v).hexdigest() for n,v in sources.items()},
        "environment":{"python":sys.version,"platform":platform.platform()},"command":sys.argv,
        "seed":"not applicable: deterministic rational interval quadrature"}
    (a.output/"report.json").write_text(json.dumps(encode(report),indent=2)+"\n")
    print(json.dumps([{"mean":str(c["mean_over_sigma"]),"status":c["status"],"enclosure":[float(c["coefficient_enclosure"].lower),float(c["coefficient_enclosure"].upper)]} for c in cases],indent=2))

if __name__=="__main__":main()
