"""Development checkpoint fixtures for five-network J0 latency and recipe tests."""
import json
from pathlib import Path
import torch
from lg_ppo import train as warm
from train_price import SEEDS,RECIPES,train
OUT=Path('results/verification/fixtures')
if __name__=='__main__':
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True, parents=True)
    bank=Path('results/teacher_banks')
    bank.mkdir(exist_ok=True)
    dest=bank/'cell.npz'
    if not dest.exists():
        source = Path(__file__).resolve().parents[1] / 'data' / 'teacher' / 'cell.npz'
        dest.symlink_to(source.resolve(strict=True))
    for seed in SEEDS:
        data=warm(OUT,'cell','full',seed,4,1024,8)
        (OUT/f'warm_{seed}.json').write_text(json.dumps(data,indent=2))
        for recipe in (RECIPES if seed==1381 else ('full',)):
            train(seed,recipe,OUT/f'cell_full_{seed}.pt',OUT,2)
