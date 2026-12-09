"""Familiar seeds only: compare infinite capacity with sum of independent one-order event calendars."""
import csv,json
from pathlib import Path
import hetero_rev1
import isolation
from evaluate import uniform
import math
from unittest.mock import patch
original_selector=isolation.resource_mode

def extract_orders(seed):
    key=0;t=0.
    while t<=480.:
        yield seed,key,t
        t-=12.*math.log(float(uniform(seed,key,0,0,0,4)));key+=1

def private_calendar(base,condition):
    assert condition=='private'
    audited=original_selector(base,'shared')
    class OneOrder(audited):
        def __init__(self,schedule,*args):
            seed,key,arrival=schedule
            super().__init__(seed,*args)
            self.queue.clear()
            self.arrival_hash=__import__('hashlib').sha256()
            self.arrival_override=[]
            self.schedule(arrival,'arrival',key)
    return OneOrder

def verify():
    checks=[]
    for case,B,order,mode in [('sensor',16,'AANN','rate'),('spread',32,'HHLL','pure')]:
        seeds=range(729100,729103)
        rows=hetero_rev1.run(case,order,B,mode,seeds=seeds,condition='isolated')
        slots=[entry for s in seeds for entry in extract_orders(s)]
        with patch.object(isolation,'resource_mode',private_calendar):
            single=hetero_rev1.run(case,order,B,mode,seeds=slots,condition='private')
        keys=['arrived','delivered','qualified','aborted','in_flight','backlog','acquired','scrapped','decisions','reads','admitted']
        for row in rows:
            subset=[r for r in single if r['seed']==row['seed']]
            assert len(subset)==row['arrived'] and all(r['arrived']==r['admitted']==1 for r in subset)
            assert all(sum(r[k] for r in subset)==row[k] for k in keys)
            assert abs(sum(r['delivered_cycle_sum'] for r in subset)-row['delivered_cycle_sum'])<1e-9
        checks.append(dict(case=case,order=order,B=B,mode=mode,shifts=len(rows),independent_order_calendars=len(single),
                           matching_integer_fields=keys,matching_cycle_time_sum_abs_tol=1e-9))
    Path('results/verification/r6_private_check.json').write_text(json.dumps(checks,indent=2)+'\n')
if __name__=='__main__':verify()
