"""Compare physical records and complete decision streams in isolated interpreters."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from ariac_cell_sim import cell_decisions
from cell import CASES
from control import decide,pack
from pd_controller import Params
from shifts import rng_tables

def replay(engine,tag):
    if engine=='oracle':
        from cell import Cell
    else:
        from cell_jims import Cell
        from policy_registry import Controller
    gains=Params(.72,1.,.08,.004,.002,3.,1)
    rng_tables(1000000,20,CASES[tag][2])
    shifts=[Cell(s,tag,gains) for s in range(1000000,1000020)]
    active=shifts.copy();digests={s.seed:hashlib.sha256() for s in shifts}
    while active:
        jobs=[(s,s.advance()) for s in active];jobs=[(s,o) for s,o in jobs if o is not None]
        if not jobs:break
        active,orders=map(list,zip(*jobs));z,mm,nn=pack(orders)
        rho=np.array([s.price() for s in active]);left=np.array([s.T-s.now for s in active])
        if engine=='oracle':
            acts,priority=decide('tree',z,mm,nn,active[0].B,left,rho,'weighted',stochastic=bool(active[0].cv))
        else:
            acts,priority,_=Controller('PD-SP-MASC').decide(active,orders)
        for i,(s,o) in enumerate(jobs):
            h=digests[s.seed]
            for value in ([s.now,o.key,*s.pd.z],z[i],mm[i],nn[i],rho[i],[acts[i],priority[i]]):
                h.update(np.asarray(value,dtype='<f8').tobytes())
            o.priority=float(priority[i]);s.act(o,int(acts[i]))
    return [dict(row=s.row(),decision_sha256=digests[s.seed].hexdigest()) for s in shifts]
if __name__=='__main__':
    engine,tag,target=sys.argv[1:]
    data=replay(engine,tag)
    Path(target).write_text(json.dumps(data,allow_nan=False))
