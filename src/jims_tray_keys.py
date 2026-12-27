"""Audit actual light-line capacity and correct pre-lock tray metadata in already run cells."""
import gzip,json
from dataclasses import replace
from jims_matrix import *
def main():
    assert not (OUT/'PREREGISTRATION_LOCKED.json').exists()
    prices=read(OUT/'selected_prices.json')
    plans=list(development())+list(production(prices))
    fixed=[]
    for _,p in plans:
        if p.tag not in ('light8','light16') or p.split=='F':continue
        old=replace(p,trays=3);src=old.file();dest=p.file()
        if not src.exists() or dest.exists():continue
        with gzip.open(src,'rt') as f:data=json.load(f)
        assert data['key']==old.key() and all(r['wip_peak']<=2 for r in data['rows'])
        # The prior runner always constructed light cells from CASES[tag], with two trays.
        from cell import CASES
        assert CASES[p.tag][3]==p.trays==2
        data['key']=p.key();data['original_metadata_key']=old.key()
        tmp=dest.with_suffix('.tmp')
        with gzip.open(tmp,'wt',compresslevel=3) as f:json.dump(data,f,separators=(',',':'),allow_nan=False)
        tmp.replace(dest);fixed.append([old.key(),p.key()])
    dump(OUT/'light_tray_metadata_audit.json',dict(promoted=fixed,actual_trays=2,physics='prior light-line construction used CASES with P=2; only metadata changed'))
if __name__=='__main__':main()
