"""Enumerate recorded historical seed fields, nested archives, and protocol ranges."""
import ast, csv, gzip, io, itertools, json, re, zipfile
from collections import Counter
from pathlib import Path
import numpy as np
SPLITS={'S':(1000000,1000019),'V4V':(1000100,1000149),'F':(1029100,1029299),'T_lat':(1030100,1030149)}
HIST={'O':(729100,729299),'H':(929100,929299),'V':(845000,845049)}
def inventory():
    observed=set()
    counts=Counter()
    sources={}
    def add(v):
        if type(v) is int: observed.add(v)
        elif isinstance(v,str) and v.strip().isdigit(): observed.add(int(v))
    def json_walk(item):
        if isinstance(item,list):
            for x in item: json_walk(x)
        elif isinstance(item,dict):
            for k,v in item.items():
                if 'seed' in k.lower() or k in ('validation','holdout','original_range'):
                    if isinstance(v,list):
                        for i in v: add(i)
                        if len(v)==2 and all(type(i) is int for i in v) and 0<=v[1]-v[0]<=500: observed.update(range(v[0],v[1]+1))
                    else: add(v)
                if isinstance(v,(dict,list)): json_walk(v)
    def scan(path,data):
        if path.endswith('.npz'):
            with np.load(io.BytesIO(data),allow_pickle=False) as z:
                for key in z.files:
                    if 'seed' in key.lower():
                        values=z[key]
                        if values.dtype.kind in 'iu':
                            for v in np.unique(values): add(int(v))
                            counts['npz_seed_arrays']+=1
        elif path.endswith('.zip'):
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for n in z.namelist():
                    if relevant(n): scan(path+'!'+n,z.read(n))
        elif path.endswith('.gz'): scan(path[:-3],gzip.decompress(data))
        elif path.endswith('.csv'):
            reader=csv.reader(io.StringIO(data.decode('utf-8-sig')))
            header=next(reader,[])
            ix=[i for i,k in enumerate(header) if 'seed' in k.lower()]
            if ix:
                counts['tables_with_seed_fields']+=1
                for row in reader:
                    for i in ix:
                        if i<len(row): add(row[i]); counts['csv_fields']+=1
        elif path.endswith('.json'):
            json_walk(json.loads(data));counts['json']+=1
        elif path.endswith(('.py','.sh','.md')):
            content=data.decode(errors='replace')
            if path.endswith('.py'):
                try: tree=ast.parse(content)
                except SyntaxError: tree=None
                if tree is not None:
                    for node in ast.walk(tree):
                        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='range' and len(node.args)>=2:
                            start,stop=node.args[:2]
                            if all(isinstance(x,ast.Constant) and type(x.value) is int for x in (start,stop)):
                                if 100000<=start.value<stop.value and stop.value-start.value<=10000:
                                    observed.update(range(start.value,stop.value));counts['literal_ranges']+=1
            # Capture literal stream IDs and explicit inclusive or range endpoints.
            for line in content.splitlines():
                if re.search(r'seed|range\(|default_rng|manual_seed',line,re.I):
                    for n in re.findall(r'(?<![\w.])\d{6,9}(?![\w.])',line):
                        if 100000<=int(n)<=2000000 and 'seed' in line.lower():
                            add(n)
    def relevant(p): return p.endswith(('.csv','.csv.gz','.json','.json.gz','.zip','.npz','.py','.sh','.md'))
    for root in [Path('inputs/frozen'),Path('inputs/probes')]:
        for file in sorted(root.rglob('*')):
            if file.is_file() and relevant(file.name):
                before=observed.copy();scan(str(file),file.read_bytes())
                for v in observed-before: sources[v]=str(file)
    ranges=[]
    for _,group in itertools.groupby(enumerate(sorted(observed)),lambda pair:pair[1]-pair[0]):
        values=[v for _,v in group];ranges.append([values[0],values[-1]])
    new_ids=[v for a,b in SPLITS.values() for v in range(a,b+1)]
    hits={v:sources[v] for v in sorted(observed.intersection(new_ids))}
    coverage={k:len(set(range(a,b+1))&observed) for k,(a,b) in HIST.items()}
    passed=not hits and len(set(new_ids))==len(new_ids) and all(coverage[k]==b-a+1 for k,(a,b) in HIST.items())
    report=dict(recorded_ranges=ranges,new_splits=SPLITS,historical_coverage=coverage,counts=counts,overlap=hits,passed=passed)
    Path('results/verification/seed_inventory.json').write_text(json.dumps(report,indent=2))
    if not passed: raise RuntimeError((hits,coverage))
if __name__=='__main__': inventory()
