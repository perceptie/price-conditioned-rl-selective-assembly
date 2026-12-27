"""Describe the actual locked latency state mixture and terminal-gate fallback counts."""
import gzip,json
from collections import Counter
from types import SimpleNamespace
import numpy as np
from ariac_cell_sim import CELL
from control import pack
from fast_belief import arrays
from jims_matrix import OUT,dump,sha
def main():
    path=OUT/'latency/trace.json.gz'
    with gzip.open(path,'rt') as f:rs=json.load(f)
    total={}
    for tag in sorted({r['tag'] for r in rs}):
        part=[r for r in rs if r['tag']==tag];B=part[0]['B'];orders=[SimpleNamespace(**r['order']) for r in part];z,_,_=pack(orders)
        _,_,amb,_=arrays(CELL,B,z);assert len(part)==2000
        total[tag]=dict(states=len(part),physical_shifts=len({r['seed'] for r in part}),roots=sum(o.r==o.n==0 for o in orders),locked_prefix=sum(o.r>0 for o in orders),last_slot=sum(o.r==3 for o in orders),exact_gate_fallback=int(np.sum(amb)),nonempty_queue=sum(any(r['queue']) for r in part))
    dump(OUT/'latency/trace_profile.json',dict(trace_sha256=sha(path),physical_shifts=len({r['seed'] for r in rs}),states=len(rs),regimes=total))
if __name__=='__main__':main()
