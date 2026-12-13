"""Post hoc paired campaign accounting. Reads the unchanged release v1.0.0."""
import csv
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "data" / "tables"
SEED, REPS = 20261212, 10000
arms = ["PD-SP-LG-PPO", "Pooled-SP-LG-PPO"]


def extract():
    c = pd.read_csv(TABLES / "closed_loop.csv")
    c = c.query('split=="F" and tag=="campaign" and fit_label=="deploy"').set_index("policy").loc[arms]
    by_key = dict(zip(c.physical_key, c.index))
    assert len(by_key) == 2
    records = []
    with gzip.open(ROOT / "data/raw_shifts/F_shifts.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            if row["physical_key"] not in by_key:
                continue
            previous, aborts, cumulative = 0, 0, 0.
            for j, snapshot in enumerate(json.loads(row["windows"]), 1):
                w = snapshot["window"]
                assert w["duration"] == 480 and w["Q"] <= w["L"]
                end = snapshot["in_cell"] + snapshot["backlog"]
                abort = previous + w["A"] - w["L"] - end
                assert abort >= 0
                aborts += abort
                on_pallet = 480*w["in_cell_wip"]
                waiting = 480*w["system_wip"] - on_pallet
                assert waiting >= -1e-8 and on_pallet >= 0
                cumulative += waiting
                assert abs(cumulative-(snapshot["system_wip_area"]-snapshot["cell_wip_area"])) < 1.e-8
                records.append(dict(policy=by_key[row["physical_key"]], seed=int(row["seed"]),
                                    window=j, arrivals=w["A"], welded=w["L"], conforming=w["Q"],
                                    terminated=abort, unfinished=end, mean_wip=w["system_wip"],
                                    order_seconds=480*w["system_wip"], waiting_seconds=waiting,
                                    on_pallet_seconds=on_pallet))
                previous = end
            assert j == 3 and aborts == int(row["aborted"])
            assert end == int(row["in_flight"]) + int(row["backlog"])
    df = pd.DataFrame(records).set_index(["policy", "seed", "window"]).sort_index()
    assert len(df) == 1200 and df.index.is_unique
    for arm in arms:
        x = df.loc[arm]
        assert x.conforming.sum() == c.loc[arm,"qualified"]
        assert x.welded.sum() == c.loc[arm,"delivered"]
        assert set(x.index.get_level_values(0)) == set(range(1029100,1029300))
    assert df.loc[arms[0]].arrivals.equals(df.loc[arms[1]].arrivals)
    return df


def summarize(df):
    draws = np.random.default_rng(SEED).integers(200, size=(REPS, 200))
    output = []
    for j in [1,2,3,"all"]:
        if j == "all":
            x = df.groupby(level=["policy","seed"]).sum()
            x["unfinished"] = df.xs(3,level="window").unfinished
            x["mean_wip"] /= 3
        else:
            x = df.xs(j,level="window")
        for col in x:
            a,b = (x.loc[k,col] for k in arms)
            d = (a-b).to_numpy()
            lo,hi = np.quantile(d[draws].mean(1), [.025,.975])
            output.append([j,col,a.mean(),b.mean(),d.mean(),lo,hi])
    return pd.DataFrame(output,columns=["window","metric","feedback","pooled","difference","lo","hi"])


def waiting_share(df):
    """Ratio of mean savings. The resampling unit is a pair of campaigns."""
    by_seed = df.groupby(level=["policy", "seed"]).sum()
    saved = by_seed.loc[arms[1]] - by_seed.loc[arms[0]]
    assert len(saved) == 200
    assert np.allclose(saved.waiting_seconds+saved.on_pallet_seconds, saved.order_seconds,
                       rtol=0, atol=1.e-8)
    draws = np.random.default_rng(SEED).integers(200, size=(REPS, 200))
    values = saved[["waiting_seconds", "order_seconds"]].to_numpy()
    wait, total = values[draws].mean(axis=1).T
    assert (total > 0).all()
    ratio = saved.waiting_seconds.mean() / saved.order_seconds.mean()
    return ratio, *np.quantile(wait/total, [.025, .975])


if __name__ == "__main__":
    data = extract()
    out = summarize(data)
    print("Waiting share of order-time savings (estimate and 95% limits)", *waiting_share(data))
    out.to_csv(TABLES / "campaign_accounting.csv", index=False, float_format="%.9f")
    print(out.round(3).to_string(index=False))
