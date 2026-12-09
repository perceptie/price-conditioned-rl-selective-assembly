"""Directed re-evaluation with matched untightened and locked-product Bellman UBs."""
import ctypes as C
import json,itertools,math,time
from fractions import Fraction as F
from pathlib import Path
from functools import lru_cache
import numpy as np
from suite import DONOR
native=C.CDLL('./build/cert_round.so')
native.folded_upper.argtypes=[C.c_long]*5
native.folded_upper.restype=C.c_double
native.mpfr_get_version.restype=C.c_char_p
assert native.mpfr_get_version()==b'4.2.1'
tight=C.CDLL('./build/tight_directed.so').tight
tight.argtypes=[C.c_int]*3+[C.c_void_p]*4+[C.c_int,C.c_void_p]
tight.restype=C.c_double
def up_fraction(x):
    a=float(x)
    return float(np.nextafter(a,np.inf)) if F(a)<x else a
def down_fraction(x):return -up_fraction(-x)
def tables(B,G):
    pm=np.empty((B+1,G,G));ga=np.empty((B+1,G));den=2*(G-1)
    var=[F(1,4*n+1) for n in range(B+2)]
    def f(rad,y,v):return native.folded_upper(rad,y,den,v.numerator,v.denominator)
    for n in range(B+1):
        for j in range(G):
            ga[n,j]=f(2*den,9*j,var[n])
            c=[math.ceil(f(9*i,9*j,var[n]-var[n+1])*2**38) for i in range(1,G)]
            pm[n,j]=np.diff([0,*c,2**38])/2**38
    assert np.all(pm>=0) and np.all(pm.sum(2)==1)
    seq=np.array([z for z in itertools.combinations_with_replacement(range(B+1),3) if sum(z)<=B],np.int32)
    term=np.zeros((len(seq),B+1,G))
    @lru_cache(maxsize=None)
    def sum_gate(counts):
        vv=sum(var[n] for n in counts)
        prod=math.prod(F(float(ga[n,0])) for n in counts)
        return [min(up_fraction(prod),f(3*(G-1),9*y,vv)) for y in range(G)]
    for i,pre in enumerate(seq):
        for n in range(B+1-sum(pre)):
            term[i,n]=sum_gate(tuple(sorted([*map(int,pre),n])))
    assert f(3*(G-1),0,F(11,10))<.85
    return pm,term,ga,seq
def solve(tag,B,G,P,folder="directed"):
    dest=Path('results/thm7')/folder/(tag+'.json')
    if dest.exists():return
    t=time.monotonic();pm,term,ga,seq=tables(B,G)
    if tag in ('busy16','overload16'):
        ref=json.loads((Path('results/thm7/pf_prior')/f'reprice_{tag}.json').read_text())['best_finite']
    else:ref=json.loads((Path('results/thm7/original')/f'{tag}_101.json').read_text())
    rho=list(map(F,ref['rho']));i,tr,w,k=rho
    costs=np.array(list(map(down_fraction,[(i+k)*F(6,5),(tr+k)*F(5,2),(tr+k)*F(3,2),(tr+k)*F(5,2)+(w+k)*4])))
    gap=35 if tag.startswith('light') else 8 if tag.startswith('overload') else 12
    K=2 if tag.startswith('light') else 3
    z={}
    for name,gates,p in [('original',np.ones_like(ga),1),('p_f',ga,P)]:
        v=tight(B,G,p,*[a.ctypes.data for a in (pm,term,gates,seq)],len(seq),costs.ctypes.data)
        resource=480*(i+tr+w+K*k)
        steady=resource+F(480,gap)*F(v)
        z[name]=dict(root_UB=v,steady_UB=up_fraction(steady),finite_UB=up_fraction(steady+F(v)))
    assert z['p_f']['finite_UB']<=z['original']['finite_UB']+1e-9
    out=dict(tag=tag,B=B,radius_bins=G,p_f_intervals=P,mpfr='4.2.1',precision=128,
             rho=[float(x) for x in rho],bellman='FE_UPWARD, no floating-point contraction; exact dyadic transition probabilities; action costs rounded down',
             transition_cdf_count=(B+1)*G*(G-1),qualifying_count_ledgers=len(seq),
             runtime_seconds=time.monotonic()-t,**z)
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    import sys
    if '--fine-high' in sys.argv:
        for tag,B in [('busy32',32),('busy_inf',64)]:solve(tag,B,51,16,'fine_high')
        sys.exit()
    for tag,B in [('busy32',32),('busy_inf',64),('busy16',16),('overload16',16),('busy8',8),('light8',8),('light16',16)]:
        solve(tag,B,25 if B>=32 else 51,32 if B>=32 else 128)

