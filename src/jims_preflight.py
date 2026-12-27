"""Production input and statistics checks on S or previously generated historical rows."""
import ctypes, itertools,json
from dataclasses import replace
import numpy as np
from jims_matrix import *
from jims_run_matrix import Plant,observe,rows
from jims_statistics import summarize
from jims_inference import compound,specifications
from policy_registry import Controller
from cell_jims import simulate
from shifts import rng_tables
from frontier import pareto
def run():
    prices=read(OUT/'selected_prices.json');pairs=list(development())+list(references(prices))+list(production(prices))
    indices=dict(pairs);geometry={}
    for k,p in pairs:assert geometry.setdefault(p,p.key())==p.key()
    assert all(k in indices for _,_,terms in specifications() for _,k in terms)
    trials=[]
    for p in [physical('S','ref11','PD-SP-LG-PPO',cal=False),physical('S','busy16','Pooled-SP-MASC',price=(.25,.15,.075),capacity=(2,1,1),trays=4),physical('S','ref01','Rolling-SPT')]:
        from cell import CASES
        cfg=(*CASES['busy16'][:3],p.trays) if p.tag=='busy16' else None
        from cell_jims import GAINS
        plants=[Plant(s,p.tag,plan=p,gains=GAINS if p.control.startswith('PD-') else None,capacity=p.capacity,cfg=cfg,calibrate=p.cal) for s in range(1000000,1000005)]
        rng_tables(1000000,5,plants[0].B)
        rec=simulate(plants,Controller(p.control,weights=str(OUT/'weights'),static=p.price),observe)
        sm=summarize(rec);trials.append(dict(tag=p.tag,control=p.control,shifts=sm['shifts'],Q=sm['qualified'],L=sm['delivered'],actual_capacity=p.capacity))
    a=np.array([[1,2],[0,0],[4,5],[2,2],[0,1]]);b=a.copy();b[0]=[0,1]
    for metric in ('Q','Y'):
        r=compound([a,b,a,b],(1,-1,-1,1),metric);assert r['delta']==0 and r['p_fraction']==1
    rng=np.random.default_rng(1381);points=rng.normal(size=(3,120,5));points[0,3,2]=np.nan;points[1,9]=points[1,10]
    flags=np.empty((3,120),np.uint8);lib=ctypes.CDLL(str(ROOT/'build/jims_frontier.so')).frontier_flags
    lib.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*2;lib(3,120,5,points.ctypes.data,flags.ctypes.data)
    assert all(np.array_equal(f,pareto(v)) for f,v in zip(flags,points))
    dump(OUT/'production_preflight.json',dict(S=trials,equal_prices_share_keys=True,all_contrasts_refer_to_design=True,paired_interaction_known_zero=True,compiled_Pareto_matches_reference=True))
if __name__=='__main__':run()
