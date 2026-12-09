"""Preregistered paired, factorial, seed-by-shift and Pareto inference."""
import ctypes,itertools,json
from functools import lru_cache
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.special import ndtr,ndtri
import stats_jims as stats
from statistics_exact import signed_rank
from jims_matrix import *
from jims_run_matrix import rows
from jims_table_io import save_table
stats.weights=lru_cache(maxsize=6)(stats.weights)
def specifications():
    def j(t,p):return ('J2','F',t,p,'deploy')
    online='PD-SP-LG-PPO';tree='PD-SP-MASC';pool='Pooled-SP-MASC'
    for t in CORE+REF:
        for f,comparisons in [('J2_primary',[(online,p) for p in ('Pooled-SP-LG-PPO',tree,'LG-PPO-EqBudget','PPO-Lagrangian')]),('J2_secondary',[(pool,tree),(pool,online),(online,'A2C')])]:
            for a,b in comparisons:yield f,t,[(1,j(t,a)),(-1,j(t,b))]
    for p in POLICIES:
        yield 'J2_factorial',p,[(s,j(t,p)) for s,t in zip((1,-1,-1,1),('ref11','ref10','ref01','ref00'))]
        for t in ('ref01','ref11'):yield 'J2_reference',t,[(1,('J2a_cal',t,p,'1')),(-1,('J2a_cal',t,p,'0'))]
    for t in CROSS:
        for r in ABL:yield 'J2a_recipe',t,[(1,('J2a_recipe',t,'full','deploy')),(-1,('J2a_recipe',t,r,'deploy'))]
        def x(a,b):return ('J2a_cross',t,a,b)
        for z in [[(1,x('1','0')),(-1,x('0','0'))],[(1,x('0','1')),(-1,x('0','0'))],[(1,x('1','1')),(-1,x('1','0')),(-1,x('0','1')),(1,x('0','0'))]]:
            yield 'J2a_cross',t,z
    for gap,p in itertools.product(('12','8'),POLICIES):
        def c(tr,cap):return ('J3',gap,tr,cap,p)
        for a,b in [(c('3','111'),c('2','111')),(c('4','111'),c('3','111')),(c('3','211'),c('3','111')),(c('3','121'),c('3','111'))]:
            yield 'J3_capacity',gap,[(1,a),(-1,b)]
def pooled(a):
    den=a[:,1].sum();return float(a[:,0].sum()/den) if den else None
def compound(sides,signs,metric):
    n=len(sides[0]);w=stats.weights(n,10000);reps=len(w)
    rankall=range(n) if metric=='Q' else [i for i in range(n) if all(a[i,1]>0 for a in sides)]
    if metric=='Q':
        dif=sum(s*a[:,0] for s,a in zip(signs,sides))
        virtual=np.column_stack((np.maximum(dif,0),np.maximum(dif,0)));ref=np.column_stack((np.maximum(-dif,0),np.maximum(-dif,0)))
        record=stats.paired(virtual,ref,'Q')
        for key in ('Q_A','L_A','Q_B','L_B'):record.pop(key)
        return record
    effects=[pooled(a) for a in sides]
    value=sum(s*v for s,v in zip(signs,effects)) if all(v is not None for v in effects) else None
    with np.errstate(divide='ignore',invalid='ignore'):
        sample=sum(s*(w@a[:,0])/(w@a[:,1]) for s,a in zip(signs,sides))
    valid=sample[np.isfinite(sample)]
    dif=[sum(s*Fraction(int(a[i,0]),int(a[i,1])) for s,a in zip(signs,sides)) for i in rankall]
    p,nz=signed_rank(dif) if dif else (None,0)
    return dict(metric=metric,delta=value,percentile95=np.quantile(valid,[.025,.975]).tolist() if len(valid) else None,bca95=None,bca_reason='pooled-ratio percentile protocol',invalid_replicates=reps-len(valid),shifts=n,rank_pairs=len(dif),nonzero_pairs=nz,p_fraction=p)
def inference(index,counts,out):
    comparisons=[];seed_rows=[]
    for fam,regime,terms in specifications():
        signs,keys=zip(*terms);sides=[counts[index[k].key()] for k in keys]
        for metric in ('Q','Y'):
            r=stats.paired(*sides,metric) if len(sides)==2 else compound(sides,signs,metric)
            scale=1/3 if regime=='campaign' and metric=='Q' else 100 if metric=='Y' else 1
            for k in ('delta','percentile95','bca95'):
                if r[k] is not None:r[k]=(np.asarray(r[k])*scale).tolist()
            comparisons.append(dict(**r,family=fam,split='F',case=regime,terms=terms,raw_QL_totals=[a.sum(0).tolist() for a in sides],units='percentage points' if metric=='Y' else 'qualified per 480 s'))
            if fam not in ('J2_primary','J2_secondary','J2a_recipe'):continue
            model_sides=[]
            for k,v in zip(keys,sides):
                individual=[(*k[:-1],str(s)) for s in SEEDS]
                model_sides.append(np.stack([counts[index[kk].key()] for kk in individual]) if all(kk in index for kk in individual) else np.tile(v,(len(SEEDS),1,1)))
            if metric=='Q':model_sides=[a[:,:,0] for a in model_sides]
            tw=stats.two_way(*model_sides,metric=metric)
            for k in ('mean','per_seed','interval'):
                if tw[k] is not None:tw[k]=[v*scale if v is not None else None for v in tw[k]] if isinstance(tw[k],list) else tw[k]*scale
            seed_rows.append(dict(family=fam,case=regime,metric=metric,terms=terms,**tw))
    stats.adjust_families(comparisons)
    expected={'J2_primary':64,'J2_secondary':48,'J2_factorial':12,'J2_reference':24,'J2a_recipe':20,'J2a_cross':12,'J3_capacity':96}
    for f,n in expected.items():assert sum(r['family']==f for r in comparisons)==2*n
    save_table(out/'paired_inference.csv',comparisons);save_table(out/'two_way_seed_shift.csv',seed_rows)
    absolute=[]
    def fit_summary(family,t,p,keys):
        data=np.stack([counts[index[k].key()] for k in keys])
        for metric in ('Q','Y'):
            if metric=='Q':
                a=data[:,:,0];zero=np.zeros_like(a)
            else:
                a=data;zero=np.zeros_like(a);zero[:,:,1]=1
            tw=stats.two_way(a,zero,metric=metric);scale=1/3 if metric=='Q' and t=='campaign' else 1
            for key in ('mean','per_seed','interval'):
                if tw[key] is not None:tw[key]=[None if v is None else v*scale for v in tw[key]] if isinstance(tw[key],list) else tw[key]*scale
            absolute.append(dict(family=family,case=t,policy_or_recipe=p,metric=metric,**tw))
    for t,p in itertools.product(CORE+REF,POLICIES[6:]):
        fit_summary('J2',t,p,[('J2','F',t,p,str(s)) for s in SEEDS])
    for t,p in itertools.product(CROSS,('full',)+ABL):
        fit_summary('J2a',t,p,[('J2a_recipe',t,p,str(s)) for s in SEEDS])
    save_table(out/'individual_fits_two_way_absolute.csv',absolute)
    return comparisons
def cloud(index,out):
    lib=ctypes.CDLL(str(ROOT/'build/jims_frontier.so')).frontier_flags
    lib.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*2
    saved=[]
    for split,e,t in itertools.product(('V4V','F'),('MASC','LG-PPO'),CLOUD):
        designs=[index[('J4',split,e,t,str(i))] for i in range(len(GRID))]+[index[('J4_PD',split,e,t)]]
        data=np.asarray([[[r[k] for k in ('Q','L','system_wip','delivered_cycle_sum','inspection_util')] for r in rows(p)] for p in designs])
        g,n,_=data.shape;w=stats.weights(n,10000);nd=np.zeros(g);grid_nd=np.zeros(g-1);valid=np.zeros(g)
        def objectives(block):
            z=np.einsum('bs,gsk->bgk',block,data,optimize=True);q,l,wip,flow,util=np.moveaxis(z,2,0)
            with np.errstate(divide='ignore',invalid='ignore'):obj=np.ascontiguousarray(np.stack((-q/n,1-q/l,wip/n,flow/l,util/n),axis=2))
            flags=np.empty((len(block),g),np.uint8);lib(len(block),g,5,obj.ctypes.data,flags.ctypes.data)
            static=np.ascontiguousarray(obj[:,:-1]);grid_flags=np.empty((len(block),g-1),np.uint8)
            lib(len(block),g-1,5,static.ctypes.data,grid_flags.ctypes.data)
            return obj,flags,grid_flags
        point,flag,grid_flag=objectives(np.ones((1,n)));boot_q=[];boot_y=[]
        for batch in np.array_split(w,100):
            z,f,gf=objectives(batch);nd+=f.sum(0);grid_nd+=gf.sum(0);valid+=np.isfinite(z).all(2).sum(0);boot_q.append(-z[:,:,0]);boot_y.append(1-z[:,:,1])
        q_samples=np.vstack(boot_q);y_samples=np.vstack(boot_y);winner=read(OUT/'frontier_selected.json')[e+'/'+t]
        for i,(v,f) in enumerate(zip(point[0],flag[0])):
            ys=y_samples[:,i];ys=ys[np.isfinite(ys)]
            saved.append(dict(split=split,engine=e,tag=t,grid=i if i<len(GRID) else 'PD',rho=GRID[i] if i<len(GRID) else None,selected_on_V4V=i==winner,Q=-v[0],Q_ci=np.quantile(q_samples[:,i],[.025,.975]).tolist(),Y=1-v[1] if np.isfinite(v[1]) else None,Y_ci=np.quantile(ys,[.025,.975]).tolist() if len(ys) else None,system_wip=v[2],flow_time=v[3] if np.isfinite(v[3]) else None,inspection_util=v[4],Q_total=int(sum(data[i,:,0])),L_total=int(sum(data[i,:,1])),nondominated=bool(f),bootstrap_frequency=nd[i]/len(w),defined_replicates=int(valid[i])))
            saved[-1].update(nondominated_within_grid=bool(grid_flag[0,i]) if i<g-1 else None,within_grid_bootstrap_frequency=grid_nd[i]/len(w) if i<g-1 else None)
    save_table(out/'pareto_cloud.csv',saved)
