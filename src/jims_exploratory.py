"""Complete deployable-controller pair ledger; descriptive comparisons are labeled by regime."""
from concurrent.futures import ProcessPoolExecutor
import itertools
from functools import lru_cache
import numpy as np
import stats_jims as stats
from jims_matrix import *
from jims_run_matrix import rows
from jims_table_io import save_table
def compare_cell(task):
    split,t,prices=task;data={}
    for p in POLICIES:data[p]=np.array([[r['Q'],r['L']] for r in rows(physical(split,t,p,prices))])
    stats.weights=lru_cache(maxsize=3)(stats.weights)
    result=[]
    for a,b in itertools.combinations(POLICIES,2):
        for metric in ('Q','Y'):
            r=stats.paired(data[a],data[b],metric)
            scale=100 if metric=='Y' else 1/3 if t=='campaign' else 1
            for k in ('delta','bca95','percentile95'):
                if r[k] is not None:r[k]=(np.asarray(r[k])*scale).tolist()
            r.update(split=split,tag=t,family='exploratory within '+t,policy_A=a,policy_B=b)
            result.append(r)
    return stats.adjust_families(result)
def main():
    prices=read(OUT/'selected_prices.json')
    jobs=[(s,t,prices) for s in ('O','H','F') for t in (CORE+REF if s=='F' else CORE)]
    with ProcessPoolExecutor(16) as pool:rs=[r for result in pool.map(compare_cell,jobs) for r in result]
    assert len(rs)==38*66*2
    save_table(OUT/'tables/exploratory_pairs.csv.gz',rs)
if __name__=='__main__':main()
