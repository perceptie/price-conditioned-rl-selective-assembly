"""Recompute the empty-cell entry diagnostic with the released models on CPU."""
from pathlib import Path
import csv
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from ariac_cell_sim import CELL, Order
from policy_registry import Controller, SEEDS, ledger


def initial(budget):
    return ledger([Order(0, 0., 0, budget)], budget)


def evaluate(recipe, ids, features):
    name = {"lag": "PPO-Lagrangian", "lg": "LG-PPO-EqBudget",
            "a2c": "A2C"}.get(recipe, "PD-SP-LG-PPO")
    ctrl = Controller(name, weights=ROOT/"models", seeds=tuple(ids), recipe=recipe)
    scores, _ = ctrl.values(features, np.zeros((1,3)), np.zeros((1,7)))
    legal = features[4]
    choice = int(np.where(legal, scores, -np.inf).argmax(1)[0])
    return choice, float(scores[0,1] - scores[0,0])


def main():
    torch.set_num_threads(1)
    for h in (25, 26):
        counts = [h//3 + int(j < h%3) for j in range(3)]
        variance = 1 + sum(CELL.v(j) for j in counts) / CELL.tau**2
        threshold = CELL.vmax / CELL.tau**2
        legal = initial(h)[4][0,1]
        assert bool(legal) == (h == 26) == (variance <= threshold)
        print(f"Allowance {h}: variance {variance:.8f}, cap {threshold:.8f}, eligible {legal}")
    seen = set()
    with (ROOT/"data/tables/root_actions.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["source"] != "V4":
                continue
            key = r["recipe"], int(r["seed"]), int(r["B"])
            assert key not in seen
            seen.add(key)
            choice, _ = evaluate(key[0], [key[1]], initial(key[2]))
            if choice != int(r["action"]):
                raise ValueError((key, choice, r["action"]))
    assert len(seen) == 270
    print(f"Verified {len(seen)} individual entry actions")
    for h in (32, 64):
        features = initial(h)
        votes = [evaluate("lag", [i], features) for i in SEEDS]
        action, gap = evaluate("lag", SEEDS, features)
        print(f"Whole-cell PPO, B={h}, installation votes {sum(a==1 for a,g in votes)}/5, "
              f"ensemble action {action}, install minus read logit {gap:.5f}")


if __name__ == "__main__":
    main()
