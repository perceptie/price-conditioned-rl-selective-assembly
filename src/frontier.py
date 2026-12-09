"""Evaluate the complete preregistered static price grid with shared shift IDs."""
import argparse,itertools,json
from pathlib import Path
import numpy as np
from cell_jims import Cell,simulate
from policy_registry import Controller

GRID=tuple(itertools.product((0,.0125,.025,.05,.10,.25),(0,.0125,.025,.075,.15),(0,.0125,.0375,.075)))
def pareto(points):
    """Columns are oriented so smaller is better. Missing yield excludes a stopped point."""
    a=np.asarray(points,float);valid=np.isfinite(a).all(1)
    return [bool(valid[i] and not np.any(valid&(a<=p).all(1)&(a<p).any(1))) for i,p in enumerate(a)]
def run(tag,engine,seeds,weights,out):
    out.mkdir(parents=True,exist_ok=True)
    for i,rho in enumerate(GRID):
        controller=Controller('Pooled-SP-'+engine,weights=str(weights),static=rho)
        path=out/f'{tag}_{engine}_{i:03}.json'
        records=simulate([Cell(s,tag) for s in seeds],controller)
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(dict(tag=tag,engine=engine,station_price=rho,shifts=records),allow_nan=False));tmp.replace(path)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True,choices=('busy16','busy64','overload16','ref11'))
    p.add_argument('--engine',required=True,choices=('MASC','LG-PPO'));p.add_argument('--split',required=True,choices=('S','V4V','F'))
    p.add_argument('--weights',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    n,k={'S':(1000000,20),'V4V':(1000100,50),'F':(1029100,200)}[a.split];run(a.tag,a.engine,range(n,n+k),a.weights,a.out/a.split)
