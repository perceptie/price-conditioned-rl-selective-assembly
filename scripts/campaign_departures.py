"""Bound the contributions of weld and termination dates to time saved.

The release has nine 160 s completion counts, without individual exit times.
Bounds below are deterministic inequalities for those counts, not intervals
for a population and not a matching of individual orders across policies.
"""
import csv
import gzip
import json

import numpy as np
import pandas as pd
from campaign_accounting import ROOT, TABLES, arms


def weld_integral(welds):
    """Bounds for the integral of the running number of welds."""
    previous = np.cumsum(welds) - welds
    # The first three completions in each interval may already have pallets.
    # Each subsequent one needs four 2.5 s visits to a single transfer robot.
    extra = (welds-3).clip(min=0)
    H = 5*extra*(extra+1)
    lower = 160*previous+H
    upper = 160*(previous+welds)-H
    if (lower > upper).any():
        raise ValueError("infeasible weld counts")
    return int(lower.sum()), int(upper.sum())


def bounds():
    p = pd.read_csv(TABLES/"closed_loop.csv")
    p = p.query('tag=="campaign" and split=="F" and fit_label=="deploy"').set_index("policy").loc[arms]
    assert (p.trays == 3).all() and set(p.capacity) == {"[1,1,1]"}
    by_key = dict(zip(p.physical_key, p.index))
    data = {}
    with gzip.open(ROOT/"data/raw_shifts/F_shifts.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            key = row["physical_key"]
            if key not in by_key:
                continue
            phase = np.array(json.loads(row["phase160_QLAR"]), dtype=np.int64)
            assert phase.shape == (9, 4) and (phase >= 0).all()
            assert phase.sum(0).tolist() == [int(row[k]) for k in ("Q","L","A","reads")]
            idx = (int(row["seed"]), by_key[key])
            assert idx not in data
            snapshots = json.loads(row["windows"])
            assert len(snapshots) == 3
            last, counts = 0, []
            for snap in snapshots:
                w = snap["window"]
                stock = snap["in_cell"] + snap["backlog"]
                counts.append(last + w["A"] - w["L"] - stock)
                last = stock
            assert min(counts)>=0 and sum(counts)==int(row["aborted"])
            data[idx] = (phase[:,2], *weld_integral(phase[:,1]),
                         snapshots[-1]["system_wip_area"], sum(counts),
                         sum(i*480*d for i,d in enumerate(counts)))
    assert len(data) == 400
    paired = []
    for seed in range(1029100, 1029300):
        a, b = [data[seed, arm] for arm in arms]
        assert np.array_equal(a[0], b[0])
        # With the same arrivals, integral(pooled WIP - feedback WIP)
        # equals integral(feedback departures - pooled departures).
        paired.append([seed, a[2], b[1], a[2]-b[1], b[3]-a[3], b[3]-a[3]-a[2]+b[1],
                       a[4], b[4], b[5]])
    return pd.DataFrame(paired, columns=["seed", "feedback_weld_upper", "pooled_weld_lower",
                         "weld_difference_upper", "order_seconds_saved", "termination_difference_lower",
                         "feedback_terminations", "pooled_terminations", "pooled_sum_time_lower"])


if __name__ == "__main__":
    frame = bounds()
    means = frame.drop(columns="seed").mean()
    print(means)
    print("Lower bound on termination share", means.termination_difference_lower / means.order_seconds_saved)
    # Each termination at time t contributes 1440-t to the departure integral.
    # Each event in either arm receives the same weight within that arm.
    df, dp = means.feedback_terminations, means.pooled_terminations
    assert df > dp > 0
    mu_p = means.pooled_sum_time_lower / dp
    lead = (means.termination_difference_lower - (df-dp)*(1440-mu_p)) / df
    print("Fixed-price mean termination time lower bound (s)", mu_p)
    print("Mean termination time lead under feedback, lower bound (s)", lead)
    frame.to_csv(TABLES/"campaign_departures.csv", index=False, float_format="%.9f")
