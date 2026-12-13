"""Replay the two deployed evaluators on the archived fixed set of tree states.

Checks integer summaries for every price and subgroup. Also reports a post hoc
counterfactual using each record's stored tree prices. All choices precede the
time-left override. These are comparisons on fixed inputs, not simulated paths.
"""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import gzip
import itertools
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from policy_registry import Controller, GAMMA, ledger

BANK = ROOT/"data/fixed_states"
ZERO = (0, 0, 0, 0.)
LEVELS = [ZERO] + [(*v, s) for v in itertools.product((0,1), repeat=3)
                   if any(v) for s in (.25, .5, 1., 1.5, 2.)]
CAP = (1,1,1,1.)
TREE_LEVEL = "recorded_tree_price"


def score(ctl, feat, prices, tree):
    q, _ = ctl.values(feat, prices, None)
    q = np.where(feat[4], q, -np.inf)
    if tree:
        ties = np.array([3,1,0,2,4])
        return np.where(q.max(1)>0, ties[q[:,ties].argmax(1)], 4)
    return q.argmax(1)


def counts(action, base):
    return dict(states=len(action), changed=int(np.sum(action!=base)),
                read=int(np.sum(action==0)), aborted=int(np.sum(action==4)),
                from_read_to_other=int(np.sum((base==0)&(action!=0))),
                to_read_from_other=int(np.sum((base!=0)&(action==0))))


def evaluate(rows, prices, model):
    label = model + "_deploy"
    tree = model == "MASC"
    ctl = Controller("PD-SP-"+model, weights=ROOT/"models")
    decisions = {v: np.full(len(rows), -1, np.int8) for v in LEVELS + [TREE_LEVEL]}
    first = np.array([r["order"]["n"] == r["order"]["r"] == 0 for r in rows])
    again = np.array([r["order"]["n"]>0 for r in rows])
    for budget in sorted({r["B"] for r in rows}):
        ids = np.flatnonzero([r["B"] == budget for r in rows])
        feat = ledger([SimpleNamespace(**rows[i]["order"]) for i in ids], budget, tree)
        again[ids] &= feat[4][:,0].astype(bool)
        for v in decisions:
            if v == TREE_LEVEL:
                price = prices[ids]
            else:
                price = np.broadcast_to(np.array(v[:3])*GAMMA*v[3], (len(ids),3))
            decisions[v][ids] = score(ctl, feat, price, tree)
        print(label, budget, len(ids), "records", flush=True)
    groups = {"all":np.ones(len(rows),bool), "root":first, "reread":again}
    reference = {(tuple(r["direction_scale"]), r["group"]):r
                 for r in json.loads((BANK/"F_summary.json").read_text()) if r["policy"]==label}
    if len(reference) != len(LEVELS)*len(groups):
        raise ValueError("incomplete price grid")
    base = decisions[ZERO]
    for level in LEVELS:
        a = decisions[level]
        if min(a)<0:
            raise ValueError("unprocessed state")
        for name, select in groups.items():
            row = reference[level, name]
            for k,v in counts(a[select], base[select]).items():
                if row[k]!=v:
                    raise ValueError((model,level,name,k,row[k],v))
    print(label, "checked", len(reference), "rows. Baseline terminations", int(sum(base==4)))
    for level in (CAP, TREE_LEVEL):
        a = decisions[level]
        cross = np.bincount(5*base+a,minlength=25).reshape(5,5)
        print(label,level,counts(a,base),"new abandon decisions", int(cross[:4,4].sum()))
        selected_orders = {(r["seed"],r["key"]) for r,op in zip(rows,a) if op==4}
        print("Distinct orders with at least one abandon decision on these inputs", len(selected_orders))
        print("Rows at zero price and columns at tested price (read, install, replace, release, stop)")
        print(cross)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with gzip.open(BANK/"F.json.gz", "rt") as f:
        rows = json.load(f)
    assert len(rows) == 20000
    assert set(Counter(r["seed"] for r in rows).values()) == {100}
    assert len({(r["seed"], r["event"]) for r in rows}) == len(rows)
    multiplicity = Counter((r["seed"],r["key"]) for r in rows)
    print("Decision records", len(rows), "orders", len(multiplicity),
          "orders sampled more than once", sum(n>1 for n in multiplicity.values()))
    recorded = np.array([r["PD_price"] for r in rows])
    print("Maximum recorded tree prices",recorded.max(axis=0))
    for model in ("LG-PPO", "MASC"):
        evaluate(rows, recorded, model)
