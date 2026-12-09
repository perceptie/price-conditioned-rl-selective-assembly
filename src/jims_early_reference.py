"""Precompute available V4V recovery references and historical full-cell comparisons."""
from jims_matrix import *
from jims_run_matrix import jobs_run,fit_prices
import torch
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    prices=fit_prices()
    available=set(POLICIES[:9])|{'PPO-Lagrangian'}
    pairs=[(k,p) for k,p in references(prices) if k[1] in available]
    pairs.extend((k,p) for k,p in production(prices) if (k[0]=='J4_PD' and k[1]=='V4V') or (k[0]=='J2' and k[1] in ('O','H') and k[3]=='PPO-Lagrangian'))
    assert all(p.split in ('V4V','O','H') for _,p in pairs)
    jobs_run(pairs,66,'early_reference')
