"""Shift-paired estimators and preregistered family adjustment."""
from fractions import Fraction
from functools import lru_cache
import numpy as np
from scipy.special import ndtr,ndtri
from statistics_exact import signed_rank,holm

def weights(n,reps):
    return np.random.default_rng(209174+n).multinomial(n,np.full(n,1/n),size=reps)
def paired(a,b,metric='Q',reps=10000):
    """Each array has aligned rows (Q,L). Preserve zero-delivery shifts."""
    a,b=np.asarray(a),np.asarray(b)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=2 or len(a)<2:raise ValueError('paired (Q,L) matrices required')
    for side in (a,b):
        if np.any(side<0) or np.any(side[:,0]>side[:,1]) or np.any(side!=side.astype(int)):raise ValueError('invalid counts')
    a=a.astype(np.int64);b=b.astype(np.int64)
    n=len(a);w=weights(n,reps)
    if metric=='Q':
        delta=a[:,0]-b[:,0];estimate=delta.mean();sample=w@delta/n;jack=(delta.sum()-delta)/(n-1)
        diffs=[int(v) for v in delta]
    elif metric=='Y':
        with np.errstate(divide='ignore',invalid='ignore'):
            estimate=a[:,0].sum()/a[:,1].sum()-b[:,0].sum()/b[:,1].sum()
            sample=(w@a[:,0])/(w@a[:,1])-(w@b[:,0])/(w@b[:,1])
        diffs=[Fraction(int(q),int(l))-Fraction(int(r),int(m)) for (q,l),(r,m) in zip(a,b) if l and m]
    else:raise ValueError(metric)
    valid=sample[np.isfinite(sample)];percentile=np.quantile(valid,[.025,.975]).tolist() if len(valid) else None
    bca=None;reason=None
    if metric=='Q':
        influence=jack.mean()-jack;den=6*np.sum(influence**2)**1.5
        prop=(sum(valid<estimate)+.5*sum(valid==estimate))/len(valid)
        if den>0 and 0<prop<1:
            z0=ndtri(prop);accel=np.sum(influence**3)/den
            z=z0+ndtri([.025,.975]);probs=ndtr(z0+z/(1-accel*z))
            if np.all(np.isfinite(probs)) and probs[0]<=probs[1]:bca=np.quantile(valid,probs).tolist()
        if bca is None:reason='degenerate bootstrap or jackknife'
    else:reason='pooled-ratio percentile protocol'
    pv,nz=signed_rank(diffs) if diffs else (None,0)
    return dict(metric=metric,delta=float(estimate) if np.isfinite(estimate) else None,percentile95=percentile,
                bca95=bca,bca_reason=reason,invalid_replicates=reps-len(valid),shifts=n,rank_pairs=len(diffs),
                nonzero_pairs=nz,p_fraction=pv,Q_A=int(a[:,0].sum()),L_A=int(a[:,1].sum()),Q_B=int(b[:,0].sum()),L_B=int(b[:,1].sum()))
def adjust_families(rows):
    groups={}
    for r in rows:groups.setdefault((r['split'],r['family'],r['metric']),[]).append(r)
    for items in groups.values():holm(items)
    return rows
@lru_cache(maxsize=3)
def crossed_weights(m, n, reps):
    """Use the same two draws as the original fixed-seed resampling for every contrast."""
    rng = np.random.default_rng(209174+n)
    s = rng.multinomial(m, np.full(m, 1/m), size=reps)
    h = rng.multinomial(n, np.full(n, 1/n), size=reps)
    s.setflags(write=False)
    h.setflags(write=False)
    return s, h

def two_way(a,b,reps=10000,metric='Q'):
    """Repeat fits and physical shifts are crossed. Ratios pool within each fit."""
    if np.shape(a)!=np.shape(b):raise ValueError('paired matrices must have the same shape')
    a,b=np.asarray(a,float),np.asarray(b,float)
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('finite observations required')
    if metric=='Q':
        if a.ndim!=2:raise ValueError('expected seed by shift counts')
    elif metric=='Y':
        if a.ndim!=3 or a.shape[2]!=2:raise ValueError('expected (Q,L) per fit and shift')
        if any((v<0).any() or (v[...,0]>v[...,1]).any() for v in (a,b)):raise ValueError('invalid counts')
    else:raise ValueError(metric)
    m,n=a.shape[:2]
    s,h=crossed_weights(m,n,reps)
    if metric=='Q':
        delta=a-b;per=delta.mean(1);result=np.einsum('ij,ij->i',s@delta,h)/(m*n)
    else:
        def ratios(v):
            denom=h@v[...,1].T
            return np.divide(h@v[...,0].T,denom,out=np.full(denom.shape,np.nan),where=denom!=0)
        with np.errstate(divide='ignore',invalid='ignore'):
            per=a[...,0].sum(1)/a[...,1].sum(1)-b[...,0].sum(1)/b[...,1].sum(1)
            diff=ratios(a)-ratios(b)
            result=np.where(s>0,s*diff,0).sum(1)/m
    finite=result[np.isfinite(result)]
    # If a fit has no welds, draws omitting it describe a different target.
    # Preserve the invalid-draw count but do not report their conditional interval.
    defined = np.isfinite(per).all()
    return dict(mean=float(per.mean()) if defined else None,
                per_seed=[float(x) if np.isfinite(x) else None for x in per],
                interval=np.quantile(finite,[.025,.975]).tolist() if defined and len(finite) else None,
                invalid_replicates=reps-len(finite),training_seeds=m,shifts=n)
