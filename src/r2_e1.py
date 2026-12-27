"""Recompute 15 E1 grids and the 120 paired experimental design cells."""
import itertools, json, multiprocessing as mp, os
from dataclasses import replace
from pathlib import Path
from elp_dp import configurations,GridDP
from evaluate import BASE,experiment
def run(case):
    lab,beta=case
    c=replace(configurations()[lab],beta=beta)
    dest=Path('results/maps_native_aligned')/f'{lab}_{beta:g}_30_161'
    if not (dest/'meta.json').exists():GridDP(c,30,161,dest,True).run()
    policies=[*BASE,'ELP-J','ELP-D',*[f'PPO/2/full/{s}' for s in (1381,2731,4621)]]
    for B in (6,8,10,12,16,20,24,30):
        experiment(f'E1_{lab}_{beta:g}_{B}',c,B,2000,policies,604140,mapdir=dest)
if __name__=='__main__':
    os.environ['SIIC_DP_BACKEND']='native'
    folder = Path(os.environ.get('SIIC_MODEL_FOLDER', 'inputs/round2_models')).resolve()
    if not folder.is_dir():
        raise SystemExit('For this historical sweep set SIIC_MODEL_FOLDER to the external E1 model directory.')
    os.environ['SIIC_MODEL_FOLDER'] = str(folder)
    tasks=list(itertools.product(configurations(),(.75,.85,.9,.94,.96)))
    with mp.get_context('fork').Pool(min(len(tasks),len(os.sched_getaffinity(0)))) as pool:pool.map(run,tasks)
