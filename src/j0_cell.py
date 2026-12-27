import json, math, resource, time
from pathlib import Path
import numpy as np,torch
from cell_jims import Cell,simulate,GAINS,reference_noise
from policy_registry import Controller,SEEDS,POLICIES
from shifts import rng_tables
from frontier import GRID,pareto
from stats_jims import paired,two_way
from statistics_exact import verify
O=Path('results/verification')
def check():
    torch.set_num_threads(1)
    result={};times=[]
    for tag in ('ref00','ref10','ref01','ref11','campaign'):
        rng_tables(1000000,20,32)
        for cap in ((1,1,1),(2,1,1),(1,2,1)):
            cells=[Cell(1000000+i,tag,capacity=cap,recovery_limits=(1.,9.)) for i in range(20)]
            rows=simulate(cells,Controller('PD-SP-MASC'))
            for s,r in zip(cells,rows):
                assert 0<=r['Q']<=r['L']<=r['A']
                assert 0<=r['in_cell_wip']<=3 and r['system_wip']>=r['in_cell_wip']
                assert r['reference_completed']==len(range(0,int(s.T),30))
                assert math.isclose(r['reference_busy_seconds'],1.2*r['reference_completed'],abs_tol=1e-9)
                for i,requested,t,reading in s.reference_log:
                    assert t>=requested+1.2-1e-9
                    bias=next((b for edge,_,b in s.intervals if t<edge),0)
                    assert reading==bias+reference_noise(s.seed,i)
                if tag=='campaign':
                    assert [w['time'] for w in r['windows']]==[480.,960.,1440.]
                    assert len(r['recovery'])==2 and np.allclose(s.actual_busy,list(s.util.values()),atol=1e-7)
            result[str((tag,cap))]=[r['Q'] for r in rows]
    # Paired exogenous workload; identical measurement path up to the first correction.
    sims=[Cell(1000000,'ref11',calibrate=c,trace=True) for c in [True,False]]
    for s in sims:simulate([s],Controller('FIFO-Fixed'))
    assert [x[:2] for x in sims[0].reference_log]==[x[:2] for x in sims[1].reference_log]
    assert all(t['estimate']==0 for t in sims[1].timeline if t['event']=='correction')
    for s in sims:
        for e in (t for t in s.timeline if t['event']=='correction'):
            past=[r[-1] for r in s.reference_log[:e['version']]]
            assert not past or s.reference_log[e['version']-1][2]<=e['time']
            estimate=sum(past[-4:])/len(past[-4:]) if past and s.calibrate else 0.
            assert e['estimate']==estimate
    # Causal state must ignore hidden truth, future events and bias labels.
    c=Cell(1000000,'ref11');o=c.advance();ctl=Controller('PD-SP-MASC')
    act,pr,rho=ctl.decide([c],[o]);o.truth.append(999);c.queue=[];c.intervals=[]
    b,p,z=ctl.decide([c],[o]);assert np.array_equal(act,b) and np.array_equal(pr,p) and np.array_equal(rho,z)
    for name in ('PD-SP-MASC','PD-SP-LG-PPO'):
        ctl=Controller(name,weights=str(O/'fixtures'))
        t=time.monotonic();rng_tables(1000000,20,32)
        cells=[Cell(i,'ref11') for i in range(1000000,1000020)]
        rows=simulate(cells,ctl);elapsed=time.monotonic()-t
        times.append(dict(controller=name,regime='ref11',shifts=20,seconds=elapsed,shifts_s=20/elapsed,decisions=sum(r['decisions'] for r in rows),rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,vram_bytes=0))
    assert len(GRID)==len(set(GRID))==120 and pareto([[0,1],[1,0],[2,2]])==[True,True,False]
    counts=np.array([[0,0],[1,2],[2,2],[0,1]]);other=np.zeros_like(counts)
    assert paired(counts,other,'Y')['delta'] is None and paired(counts,other)['shifts']==4
    assert two_way(np.ones((5,20)),np.zeros((5,20)))['interval']==[1.,1.]
    (O/'j0_cell.json').write_text(json.dumps(dict(tests=result,calibration=True,causal=True,stats=verify(),smoke=times),indent=2))
if __name__=='__main__':check()
