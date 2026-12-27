"""Direct physical counter replay against the original four ARIAC plant configurations."""
import json,sys
from pathlib import Path
import torch
import ariac_cell_sim as sim
from shifts import rng_tables
def run(engine):
    torch.set_num_threads(1)
    if engine=='v4':
        from cell_jims import Cell,simulate
        from policy_registry import Controller
    out={}
    for tag,cfg in sim.CONFIGS.items():
        rng_tables(1000000,20,cfg[2])
        for policy in ('FIFO-Fixed','MASC-Cell'):
            if engine=='oracle':
                shifts=[sim.Shift(i,cfg) for i in range(1000000,1000020)]
                rows=sim.simulate(policy,shifts)
                for r in rows:r.pop('amortized_decision_ms')
            else:
                rows=simulate([Cell(i,tag) for i in range(1000000,1000020)],Controller(policy))
            out[f'{tag}/{policy}']=rows
    return out
if __name__=='__main__':
    engine,path=sys.argv[1:];doc=run(engine);dest=Path(path)
    if engine=='oracle':dest.write_text(json.dumps(doc))
    else:
        oracle=json.loads(dest.read_text())
        for k,ref in oracle.items():
            for a,b in zip(ref,doc[k],strict=True):
                assert all(b[field]==value for field,value in a.items()),(k,a,b)
        result=dict(configurations=len(oracle)//2,policies=['FIFO-Fixed','MASC-Cell'],paired_shifts=sum(map(len,oracle.values())),all_fields_exact=True)
        (dest.parent/'original_shift_check.json').write_text(json.dumps(result,indent=2))
