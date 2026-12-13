from pathlib import Path
import ctypes as C
from functools import lru_cache
import numpy as np
from scipy.special import ndtri
from core_model import bounds,qualifies_many,spectral_batch,quality
lib=C.CDLL(str(Path(__file__).resolve().parents[2]/'build/hetero_tree.so'));P=C.c_void_p
lib.tree_create.argtypes=[C.c_double]*4+[C.c_int,P,P,P];lib.tree_create.restype=P
lib.tree_price.argtypes=[P]+[C.c_double]*4;lib.tree_batch.argtypes=[P,C.c_int,P,P,C.c_int,P,P]
@lru_cache(None)
def engine(tau,sigma,a,b,price):
    ts,ss,aa=map(lambda z:np.array(z,float),(tau,sigma,a))
    ptr=lib.tree_create(b,.85,(b/ndtri(.925))**2,1.,len(aa),aa.ctypes.data,ts.ctypes.data,ss.ctypes.data)
    lib.tree_price(ptr,*price);return ptr
def score(st,mk,ts,ss,aa,b,price=(0.,0.,0.,0.)):
    st=np.ascontiguousarray(st,dtype='d');mk=np.ascontiguousarray(mk,dtype='B')
    q=np.empty((len(st),5));a=np.empty(len(st),'int64')
    lib.tree_batch(engine(tuple(ts),tuple(ss),tuple(aa),b,tuple(price)),len(st),st.ctypes.data,mk.ctypes.data,0,q.ctypes.data,a.ctypes.data)
    return a,q
def terminal(mm,vv,aa,b,target):
    """Certified comparison to each row's target; used also at the physical gate."""
    lo,hi=bounds(mm,vv,aa,b);out=(lo+hi)/2
    for N in [24,72,180,500]:
        ix=np.flatnonzero((lo<=target+1e-11)&(hi>=target-1e-11)&(hi-lo>1e-11))
        if not len(ix):break
        for ii in np.array_split(ix,max(1,(len(ix)+127)//128)):
            est=spectral_batch(mm[ii],vv[ii],aa,b,N)
            peaks=np.exp(-.5*np.maximum(abs(mm[ii])-aa,0)**2/vv[ii])/np.sqrt(2*np.pi*vv[ii])
            err=2/(np.pi*len(aa))*np.prod(2*peaks*sum(aa)/(np.pi*N),axis=1)+2e-13
            lo[ii]=np.maximum(lo[ii],est-err);hi[ii]=np.minimum(hi[ii],est+err);out[ii]=np.clip(est,lo[ii],hi[ii])
    for i in np.flatnonzero((lo<=target+1e-11)&(hi>=target-1e-11)&(hi-lo>1e-11)):
        out[i]=quality(list(zip(mm[i],vv[i],aa)),b)
    return out
