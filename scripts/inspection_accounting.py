"""Post hoc resource accounting for the four matched-load budgets of the order policies.

Run from a checkout with the F release asset present. All ratios use pooled
counts. Bootstrap draws keep the same shift indices across budgets and policies.
"""
from pathlib import Path
import csv
import gzip
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / 'data'
TAB = ROOT / 'tables'
BUDGETS = (8, 16, 32, 64)
ARMS = ('LG-PPO-EqBudget', 'PD-SP-LG-PPO', 'Pooled-SP-LG-PPO', 'PD-SP-MASC')
SEED = 20261213
N = 200
SEEDS = range(1029100, 1029300)


def shifts():
    cases = pd.read_csv(TAB/'closed_loop.csv').query('split=="F" and fit_label=="deploy"')
    selected = cases[cases.policy.isin(ARMS) & cases.tag.isin([f'busy{b}' for b in BUDGETS])]
    assert len(selected) == selected.physical_key.nunique() == 16
    assert (selected.nominal_gap_seconds == 12).all() and (selected.trays == 3).all()
    diagnostic = cases.query('policy=="PPO-Lagrangian" and tag=="busy32"')
    assert len(diagnostic) == 1 and diagnostic.read_budget.iat[0] == 32
    key32 = diagnostic.physical_key.iat[0]
    counts32 = {}
    ids = selected.set_index('physical_key')
    runs = {}
    with gzip.open(ROOT/'raw_shifts'/'F_shifts.csv.gz', 'rt', newline='') as f:
        for row in csv.DictReader(f):
            key = row['physical_key']
            if key == key32:
                seed = int(row["seed"])
                assert seed not in counts32 and int(row["reference_completed"]) == 0
                counts32[seed] = [int(row[k]) for k in
                                  ("reads","L","Q","aborted","in_flight","backlog","A")]
            if key not in ids.index:
                continue
            assert row['split'] == 'F' and float(row['duration']) == 480
            a, n, l, q, d, u, b = (int(row[k]) for k in
                ('A','reads','L','Q','aborted','in_flight','backlog'))
            assert a == l+d+u+b and 0 <= q <= l and n <= 400 and int(row['reference_completed'])==0
            ident = (key, int(row['seed']))
            assert ident not in runs
            runs[ident] = a,n,l,q
    assert len(runs) == len(selected)*N
    assert set(counts32) == set(SEEDS)
    n, l, q, d, active, waiting, arrivals = np.sum(list(counts32.values()), axis=0)
    assert l + d + active + waiting == arrivals
    # Charge the full allowance to every welded or open order. The remaining
    # reads must have belonged to terminated orders, even if a pallet was reused.
    bound = max(0, n-32*(l+active+waiting))
    print(f"Whole-cell PPO busy32: {n} reads, {l} welds, {q} conforming, "
          f"{d} terminations, {active+waiting} open. Lower bound {bound} ({bound/n:.5%}).")
    common = None
    for key, info in ids.iterrows():
        matrix = np.array([runs[key,s] for s in SEEDS])
        if common is None:
            common = matrix[:,0]
        assert np.array_equal(common, matrix[:,0])
        assert matrix[:,2].sum()==info.delivered and matrix[:,3].sum()==info.qualified
        assert abs(matrix[:,1].mean()-info.mean_shift_reads)<1e-9
        yield info.policy, int(info.read_budget), matrix


def ratios(totals):
    _, n, l, q = totals.T
    assert (l>0).all()
    return np.column_stack((n/N, n/l, l/N, q/l, q/N))


def build():
    draws = np.random.default_rng(SEED).integers(N, size=(10000,N))
    rows = []
    for policy, budget, x in shifts():
        mean = ratios(x.sum(axis=0)[None])[0]
        boot = ratios(x[draws].sum(axis=1))
        low, high = np.quantile(boot,[.025,.975],axis=0)
        assert abs(mean[0]*mean[3]/mean[1]-mean[4]) < 1e-12
        for m, est, lo, hi in zip(('reads','reads_per_weld','welds','yield','output'),mean,low,high):
            rows.append((policy,budget,m,est,lo,hi))
    out = pd.DataFrame(rows, columns=['policy','budget','metric','estimate','lo','hi'])
    out.to_csv(TAB/'inspection_accounting.csv',index=False,float_format='%.9f')
    print(out.pivot(index=['policy','budget'],columns='metric',values='estimate').round(4))

if __name__ == '__main__':
    build()
