"""Development checkpoint fixtures for five-network J0 latency and recipe tests."""
import json
from pathlib import Path
import torch
from lg_ppo import train as warm
from train_price import SEEDS,RECIPES,train
OUT=Path('results/verification/fixtures')
if __name__=='__main__':
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True)
    bank=Path('results/teacher_banks')
    bank.mkdir(exist_ok=True)
    dest=bank/'cell.npz'
    if not dest.exists():dest.symlink_to(Path('inputs/frozen/experiments_v2/results/teacher_banks/cell.npz').resolve())
    for seed in SEEDS:
        data=warm(OUT,'cell','full',seed,4,1024,8)
        (OUT/f'warm_{seed}.json').write_text(json.dumps(data,indent=2))
        for recipe in (RECIPES if seed==1381 else ('full',)):
            train(seed,recipe,OUT/f'cell_full_{seed}.pt',OUT,2)
