"""Exploratory, paired break-even curves. Run with the original F release archive.

Each bootstrap unit is the entire matched three-window campaign. No cost or
profit data were observed. The horizontal coordinate is an assumed ratio c/v.
"""
import numpy as np
import pandas as pd
from campaign_accounting import extract, arms, SEED, REPS, TABLES


def tradeoff(df):
    total = df.groupby(level=['policy','seed']).sum()
    diff = total.loc[arms[0]] - total.loc[arms[1]]
    keep = ['conforming', 'terminated', 'order_seconds']
    assert len(diff) == 200 and (diff.arrivals == 0).all()
    x = diff[keep].to_numpy()
    ix = np.random.default_rng(SEED).integers(len(x), size=(REPS,len(x)))
    q, d, s = np.vstack((x.mean(axis=0), x[ix].mean(axis=1))).T
    assert np.all(s < 0), 'Unstable denominator for break-even curve'
    data = []
    for c in np.linspace(0,2,101):
        # Order-minutes saved are -s/60. Numerator is the loss, in module equivalents.
        h = (-q + c*d)/(-s/60)
        l, u = np.quantile(h[1:],[.025,.975])
        data.append([c,h[0],l,u])
    return pd.DataFrame(data,columns=['termination_per_module','value_per_order_minute','lo','hi'])


if __name__ == '__main__':
    out = tradeoff(extract())
    out.to_csv(TABLES/'campaign_tradeoff.csv',index=False,float_format='%.9f')
    print(out.iloc[::25].to_string(index=False))
