import json,itertools
from pathlib import Path
import numpy as np,torch
from cell_jims import Cell,simulate
from policy_registry import Controller,SEEDS,POLICIES
from train_price import Prices,GAMMA
from ariac_cell_sim import Order
from stats_jims import paired
def check():
    rng=torch.Generator().manual_seed(1381);n=65000
    sampler=Prices(n,'cpu',rng,'full');station=sampler.station.clone()
    nonzero=~sampler.zero;old_switch=sampler.switch.clone()
    assert torch.all((station>=0)&(station<=torch.tensor(GAMMA))) and abs(float(sampler.zero.float().mean())-.25)<.01
    assert abs(float(sampler.switch[nonzero].float().mean())-.5)<.01
    changed=sampler.update(torch.zeros(n,dtype=torch.bool),.15)
    assert abs(float(changed[nonzero&old_switch].float().mean())-.20)<.01
    assert torch.equal(station[~changed],sampler.station[~changed])
    assert (sampler.station[sampler.zero]==0).all()
    cap=torch.tensor(GAMMA)
    code=(station>0).long()@torch.tensor([1,2,4])
    assert set(code.tolist())==set(range(8)) and (station.eq(cap).any(1)).any()
    # Reference priority on two stations, including a request already waiting.
    s=Cell(1000000,'ref11',capacity=(2,1,1),trace=True);s.queue=[]
    orders=[Order(i,0.,i,32) for i in range(3)]
    for o in orders:s.orders[o.key]=o;s.request(o,'read')
    assert s.busy['inspection']=={0:(0,'read'),1:(1,'read')}
    s.now=.3;s.resources['inspection'].append((17,'reference',.3));s.start('inspection')
    assert s.busy['inspection'][0]==(0,'read')
    s.now=1.2;s.complete_event(0,('inspection',0,'read'))
    assert s.busy['inspection']=={0:(17,'reference'),1:(1,'read')}
    assert s.resources['inspection'][0][:2]==(2,'read')
    ROOT=Path('results/verification')
    rows=[]
    for name in POLICIES:
        weights=ROOT/('lag_smoke' if name=='PPO-Lagrangian' else 'fixtures')
        seeds=(1381,) if name in ('A2C','LG-PPO-EqBudget','PPO-Lagrangian') else SEEDS
        static=(.025,.0125,0.) if name.startswith('Pooled') else {'busy16':(.025,0.,0.)} if name.startswith('Matched') else None
        ctl=Controller(name,str(weights),seeds=seeds,static=static)
        row=simulate([Cell(1000000,'busy16')],ctl)[0]
        rows.append(dict(controller=name,Q=row['Q'],L=row['L'],A=row['A']))
    s=Cell(1000000,'busy16');o=s.advance();s.pd.z=[20.,17.,11.]
    cross=[]
    for engine in ('MASC','LG-PPO'):
        c=Controller(f'PD-SP-{engine}',weights=str(ROOT/'fixtures'))
        for c.action_price,c.priority_price in itertools.product((False,True),repeat=2):
            a,p,_=c.decide([s],[o]);cross.append((engine,c.action_price,c.priority_price,int(a[0]),float(p[0])))
        d=list(c.price_response([o],16,[(1.,0.,0.),(0.,1.,0.),(0.,0.,1.),(1.,1.,1.)]))
        assert len(d)==20 and max(r['scale'] for r in d)==2.
    paired_delta=paired(np.array([[0,0],[0,0]],dtype=np.uint8),np.array([[1,1],[1,1]],dtype=np.uint8))
    assert paired_delta['delta']==-1
    (ROOT/'protocol_tests.json').write_text(json.dumps(dict(sampler_n=n,switch_rate=float(changed[nonzero&old_switch].float().mean()),
                    tie_break_and_reference_priority=True,real_shift_controllers=rows,cross=cross,price_diagnostic_rows_per_engine=20),indent=2))
if __name__=='__main__':check()
