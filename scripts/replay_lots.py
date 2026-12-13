"""Replay 200 lots per offset and decision rule and verify every lot total."""
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src/benchmarks"), str(ROOT/"src")]
from lot_shift import run


class Totals:
    def __init__(self):
        self.values = {}

    def writerow(self, row):
        mu, mode, lot, order, release, conforming = row[:6]
        key = (mu, mode, lot)
        q, l, n = self.values.get(key, (0, 0, 0))
        if n+1 != order:
            raise ValueError((key, n, order))
        self.values[key] = q+int(conforming), l+int(release), n+1


if __name__ == "__main__":
    truth = {}
    with (ROOT/"data/benchmarks/e3b_lot_drift_counts.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            key = (float(r["mu"]), r["mode"], int(r["shift"]))
            if key in truth:
                raise ValueError(("duplicate", key))
            truth[key] = tuple(int(r[k]) for k in ["qualified", "delivered", "orders"])
    if len(truth) != 3200:
        raise ValueError("expected 3,200 lots")
    totals = Totals()
    for mode in ("iid", "gate", "anticip", "oracle"):
        for offset in (0., .25, .5, .75):
            run(offset, mode, totals)
            print(f"{mode} {offset}: 200 lots", flush=True)
    errors = [k for k in truth if totals.values.get(k) != truth[k]]
    if totals.values.keys() != truth.keys() or errors:
        raise ValueError((len(errors), errors[:12]))
    print("Verified 3,200 lots of 40 orders each.")
