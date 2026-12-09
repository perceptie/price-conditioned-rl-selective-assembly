"""Stream every physical result to a compressed relational table; keep logical aliases in the index."""
import csv,gzip,hashlib,json,os
from jims_matrix import *
from jims_run_matrix import rows,verify_lock
def export():
    verify_lock();summary=read(OUT/'tables/completeness.json');out=OUT/'raw_export';out.mkdir(exist_ok=True)
    designs=read(OUT/'evaluation_index.json');seen=set();total=0;by_split={}
    columns=set()
    for z in designs:
        if z['key'] in seen:continue
        seen.add(z['key']);p=Physical(**z['physical'])
        # All optional fields depend on the regime or PD trace. Inspect all unique schemas.
        columns.update(rows(p)[0])
    columns=['physical_key','split']+sorted(columns);seen.clear()
    for split in ('V4V','O','H','F'):
        path=out/(split+'_shifts.csv.gz');tmp=path.with_suffix('.tmp');n=0
        with gzip.open(tmp,'wt',encoding='utf-8',newline='',compresslevel=5) as f:
            w=csv.DictWriter(f,columns);w.writeheader()
            for z in designs:
                if z['physical']['split']!=split or z['key'] in seen:continue
                p=Physical(**z['physical']);key=p.key();assert key==z['key'];seen.add(key)
                for row in rows(p):
                    items={k:json.dumps(v,separators=(',',':'),allow_nan=False) if isinstance(v,(list,dict)) else v for k,v in row.items()}
                    w.writerow(dict(physical_key=key,split=split,**items));n+=1
        tmp.replace(path);by_split[split]=n;total+=n
    assert total==summary['unique_shift_rows'] and len(seen)==summary['physical_cells']
    dump(out/'export_check.json',dict(unique_rows=total,unique_physical_cells=len(seen),by_split=by_split,join='evaluation_index.json maps logical hypotheses to physical_key; nested columns are JSON. Empty scalar values represent undefined rates or quantiles.'))
if __name__=='__main__':export()
