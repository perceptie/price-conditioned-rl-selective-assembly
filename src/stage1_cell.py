"""Generate a paired cell-full warm start for a single prespecified model seed."""
import argparse,hashlib,json
from pathlib import Path
import torch
from lg_ppo import train
from train_price import SEEDS
def fit(seed,out):
    teaching=Path('results/teacher_banks')
    teaching.mkdir(parents=True,exist_ok=True)
    archived=Path('inputs/frozen/experiments_v2/results/teacher_banks/cell.npz').resolve()
    try:(teaching/'cell.npz').symlink_to(archived)
    except FileExistsError:pass
    if hashlib.sha256((teaching/'cell.npz').read_bytes()).hexdigest()!='0607ce071b91f921e86972bc111c64ce5093c32dbf3b12a7306c8351c841f2d9':
        raise ValueError('Cell demonstration bank differs from the frozen stage-1 source')
    torch.use_deterministic_algorithms(True);torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=True)
    record=train(out,'cell','full',seed,320,1024,8)
    record['teacher_sha256']=hashlib.sha256((teaching/'cell.npz').read_bytes()).hexdigest()
    record['checkpoint_sha256']=hashlib.sha256((out/f'cell_full_{seed}.pt').read_bytes()).hexdigest()
    (out/f'cell_full_{seed}.json').write_text(json.dumps(record,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();fit(a.seed,a.out)
