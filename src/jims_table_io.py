import csv,gzip,json
from pathlib import Path
import numpy as np

def plain(o):
    if isinstance(o,np.generic):return o.item()
    raise TypeError(type(o).__name__)
def save_table(path,records):
    records=list(records)
    if not records:raise ValueError(f'empty {path}')
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp');keys=list(dict.fromkeys(k for r in records for k in r))
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(tmp,'wt',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader()
        for row in records:w.writerow({k:json.dumps(v,default=plain,separators=(',',':'),allow_nan=False) if isinstance(v,(list,tuple,dict)) else v for k,v in row.items()})
    tmp.replace(path)
