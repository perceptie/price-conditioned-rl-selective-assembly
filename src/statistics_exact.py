"""Exact two-sided signed-rank distribution conditional on observed absolute ranks."""
from collections import Counter
from fractions import Fraction
from functools import reduce
from math import gcd
import numpy as np

def signed_rank(differences):
    signs=Counter();positive=Counter()
    for d in differences:
        if d:
            a=abs(d);signs[a]+=1
            if d>0:positive[a]+=1
    n=sum(signs.values())
    if not n:return Fraction(1),0
    ranks=[];total=0;observed=0;before=0
    for a,c in sorted(signs.items()):
        r=2*before+c+1
        ranks.extend([r]*c);observed+=positive[a]*r;total+=c*r;before+=c
    divisor=reduce(gcd,ranks)
    cutoff=min(observed,total-observed)//divisor
    # Encode the integer coefficients of product(1+x^rank) in base 2^(n+1).
    # No coefficient or partial sum can carry in this base. Truncation is exact.
    width=n+1;mask=(1<<((cutoff+1)*width))-1;poly=1
    for r in ranks:
        j=r//divisor
        if j<=cutoff:poly=(poly+(poly<<(j*width)))&mask
    tail=poly%((1<<width)-1)
    return min(Fraction(1),Fraction(2*tail,1<<n)),n

def holm(rows):
    valid=[r for r in rows if r['p_fraction'] is not None]
    valid.sort(key=lambda r:r['p_fraction'])
    prev=Fraction(0)
    for i,r in enumerate(valid):
        p=r['p_fraction'];prev=max(prev,min(Fraction(1),p*(len(valid)-i)))
        r.update(p=float(p),p_exact=str(p),p_holm=float(prev),p_holm_exact=str(prev),family_size=len(valid))
    for r in rows:
        if r['p_fraction'] is None:r.update(p=None,p_exact='',p_holm=None,p_holm_exact='',family_size=len(valid))
        del r['p_fraction']

def verify():
    from itertools import product
    rng=np.random.default_rng(290813)
    cases=[tuple(Fraction(int(x),int(y)) for x,y in zip(rng.integers(-4,5,k),rng.integers(1,5,k))) for k in range(1,10) for _ in range(12)]
    for ds in cases+[(1,2,-2,-3),(Fraction(1,3),-Fraction(2,6),0,Fraction(1,7)),(0,0),(0,-1,-1)]:
        a=[abs(x) for x in ds if x]
        ranks=[2*sum(y<x for y in a)+1+sum(y==x for y in a) for x in a]
        t=sum(r for r,x in zip(ranks,[x for x in ds if x]) if x>0)
        hits=sum(sum(r*b for r,b in zip(ranks,bits))<=min(t,sum(ranks)-t) for bits in product([0,1],repeat=len(a)))
        assert signed_rank(ds)[0]==min(Fraction(1),Fraction(2*hits,2**len(a)))


    probes=[{'p_fraction':Fraction(1,100)},{'p_fraction':Fraction(1,25)},{'p_fraction':None},{'p_fraction':Fraction(3,100)}]
    holm(probes)
    assert [r['p_holm_exact'] for r in probes]==['3/100','3/50','','3/50']
    return dict(brute_force_sign_assignments_cases=len(cases)+4,all_matched=True,holm_known_answer=True,zeros='Wilcox discard',rank='twice the exact tied midrank')
