"""Promote pre-lock development cells with equivalent integer/float prices to canonical keys."""
import gzip,json,hashlib
from dataclasses import asdict
from jims_matrix import *
def main():
    assert not (OUT/'PREREGISTRATION_LOCKED.json').exists()
    migrated=[];verified=0
    for _,p in development():
        oldkey=hashlib.sha256(json.dumps(asdict(p),sort_keys=True).encode()).hexdigest()[:24]
        src=p.file().with_name(oldkey+'.json.gz');dest=p.file()
        if src==dest or not src.exists():continue
        with gzip.open(src,'rt') as f:data=json.load(f)
        assert data['key']==oldkey
        if dest.exists():
            with gzip.open(dest,'rt') as f:other=json.load(f)
            assert other['key']==p.key() and data['rows']==other['rows'];verified+=1
        else:
            data['key']=p.key();data['development_original_key']=oldkey
            tmp=dest.with_suffix('.promoting')
            with gzip.open(tmp,'wt',compresslevel=3) as f:json.dump(data,f,separators=(',',':'),allow_nan=False)
            tmp.replace(dest);migrated.append([oldkey,p.key()])
    assert all(p.file().exists() for _,p in development())
    by_value={}
    for _,p in development():
        assert by_value.setdefault(p,p.key())==p.key()
    dump(OUT/'price_key_audit.json',dict(migrated=migrated,duplicate_rows_compared=verified,protocol='Before F lock. Integer and binary64 numerical equality for station prices. All original raw files retained.'))
if __name__=='__main__':main()
