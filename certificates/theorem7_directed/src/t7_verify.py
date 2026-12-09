"""Run nine independent DP configurations in an empty directory, preserving expected JSON."""
import json, sys, platform, subprocess, time
from pathlib import Path
import numpy as np
from fluid_certificate import solve
bundle = Path(sys.argv[1])
records = []
targets = sorted((bundle / 'expected').glob('*/*.json'),
                 key=lambda p:(p.name != 'busy_inf.json', p.parent.name != 'fine_high', str(p)))
assert len(targets)==9
for p in targets:
    expected=json.loads(p.read_text())
    dest=Path('results/thm7')/p.parent.name/p.name
    assert not dest.exists()
    solve(expected['tag'],expected['B'],expected['radius_bins'],expected['p_f_intervals'],p.parent.name)
    observed=json.loads(dest.read_text())
    seconds=observed.pop('runtime_seconds')
    expected.pop('runtime_seconds')
    if observed!=expected: raise ValueError((p,observed,expected))
    records.append(dict(configuration=p.parent.name+'/'+p.stem,exact_endpoint_matches=6,
                        metadata_match=True,seconds=seconds,original=observed['original'],p_f=observed['p_f']))
    print(p.parent.name,p.stem,'matched',seconds,flush=True)
log=dict(configurations=records,compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
         python=platform.python_version(),numpy=np.__version__,mpfr='4.2.1',comparison="all JSON values exactly equal except runtime_seconds")
Path(sys.argv[2]).write_text(json.dumps(log,indent=2)+'\n')
