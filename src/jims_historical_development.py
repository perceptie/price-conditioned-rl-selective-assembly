"""Run the historical splits as soon as their own input weights and V4V prices are ready."""
from jims_matrix import *
from jims_run_matrix import fit_prices,jobs_run
import argparse,torch
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--workers',type=int,required=True);args=a.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    prices=fit_prices()
    eligible=POLICIES[:9]
    jobs=[(key,p) for key,p in production(prices) if key[0]=='J2' and key[1] in ('O','H') and key[3] in eligible]
    assert len(jobs)==2*11*9 and all(p.split in ('O','H') for _,p in jobs)
    jobs_run(jobs,args.workers,'historical_v4')
