"""Recompute paired production and routing comparisons from the released counts.

Use a recent CPU build of PyTorch for the production policy registry. This
script reads no model weights. It creates tables only in a temporary directory.
"""
import csv
import gzip
import hashlib
import itertools
import json
import math
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "data/tables"
BENCH = ROOT / "data/benchmarks"
RAW = ROOT / "data/raw_shifts"
sys.path.insert(0, str(ROOT / "src"))
os.environ["JIMS_ROOT"] = str(ROOT)
from jims_matrix import SPLIT
from jims_inference import inference
from jims_statistics import summarize
from r6_statistics import read, causal
from statistics_exact import verify

FILES = {
    "O": (25400, "d9825861744696f74aa4e5daf9c11e0112282e4e4d733ae52af4d89db95d2336"),
    "H": (25400, "798f5294096b1b81d45d3ee2c3a3c5739d57ade228897cb55d160676d5d12e5c"),
    "V4V": (55500, "28f3616be5ebd2f7cd5b0b23138c693908899df397fc939d2defd2fdc33603fb"),
    "F": (389000, "efb8eb804642c582899b0128ad7c258abcc691d3e6b9fc42c3ac4a63762ff9e4"),
}
JSON_FIELDS = {"recovery", "mean_queue", "peak_station_occupancy", "windows",
               "action_price_mean", "time_price_mean"}
SKIP_FIELDS = {"physical_key", "split", "phase160_QLAR", "price20", "queue20"}


@dataclass(frozen=True)
class Run:
    ident: str

    def key(self):
        return self.ident


def equal(actual, expected):
    if isinstance(actual, (list, tuple)):
        return (isinstance(expected, (list, tuple)) and len(actual) == len(expected)
                and all(equal(a, b) for a, b in zip(actual, expected)))
    if isinstance(actual, float):
        return isinstance(expected, (int, float)) and math.isclose(
            actual, expected, rel_tol=2e-12, abs_tol=2e-13)
    return actual == expected


def decode(text):
    if text == "":
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def compare_table(actual, expected):
    got, want = read(actual), read(expected)
    if len(got) != len(want) or not got:
        raise ValueError(f"{actual.name}: {len(got)} rows, expected {len(want)}")
    for number, (a, b) in enumerate(zip(got, want), 2):
        if a.keys() != b.keys():
            raise ValueError(f"{actual.name}: check columns {a.keys() ^ b.keys()}")
        for k in b:
            if a[k] == b[k]:
                continue
            if k.endswith("_exact") or not equal(decode(a[k]), decode(b[k])):
                raise ValueError((actual.name, number, k, a[k], b[k]))
    print(f"{actual.name}: {len(got)} rows checked", flush=True)


def parse_row(row):
    def number(k, s):
        if not s:
            return None
        if k in JSON_FIELDS:
            return json.loads(s)
        return int(s) if s.isdigit() else float(s)
    return {k: number(k, s) for k, s in row.items() if k not in SKIP_FIELDS}


def check_run(r, info):
    if (r["A"], r["Q"], r["L"]) != (r["arrived"], r["qualified"], r["delivered"]):
        raise ValueError("inconsistent counts")
    if not (0 <= r["Q"] <= r["L"] <= r["admitted"] <= r["arrived"]
            and r["arrived"] == r["admitted"] + r["backlog"]
            and r["admitted"] == r["L"] + r["aborted"] + r["in_flight"]):
        raise ValueError("order conservation")
    if r["duration"] != int(info["horizon_seconds"]):
        raise ValueError("incorrect horizon")
    cap = json.loads(info["capacity"])
    if len(cap) != 3 or any(x > y for x, y in zip(r["peak_station_occupancy"], cap, strict=True)):
        raise ValueError("station occupancy")
    if any(not 0 <= r[f"{s}_util"] <= 1 + 1e-11 for s in ("inspection", "transfer", "weld")):
        raise ValueError("invalid utilization")
    if info["tag"] == "campaign":
        if len(r["windows"]) != 3 or any(
                sum(w["window"][k] for w in r["windows"]) != r[k] for k in ("A", "Q", "L")):
            raise ValueError("campaign totals")


def check_production(out):
    references = read(TAB / "all_engineering_cells.csv.gz")
    by_run = defaultdict(list)
    index, counts = {}, {}
    for record in references:
        key = record["physical_key"]
        by_run[key].append(record)
        index[tuple(json.loads(record["logical"]))] = Run(key)
    if len(index) != len(references) or len(index) != 3492:
        raise ValueError("missing or repeated logical cells")
    for split, (expected, sha) in FILES.items():
        file = RAW / (("V_val" if split == "V4V" else split) + "_shifts.csv.gz")
        with file.open("rb") as fp:
            if hashlib.file_digest(fp, "sha256").hexdigest() != sha:
                raise ValueError(f"wrong input: {file.name}")
        start, n = SPLIT[split]
        total = 0
        with gzip.open(file, "rt", newline="") as fp:
            for key, group in itertools.groupby(csv.DictReader(fp), key=lambda r: r["physical_key"]):
                if key in counts or key not in by_run:
                    raise ValueError(f"unexpected physical key {key}")
                runs = []
                for row in group:
                    if row["split"] != split:
                        raise ValueError("incorrect sample")
                    r = parse_row(row)
                    check_run(r, by_run[key][0])
                    runs.append(r)
                if [r["seed"] for r in runs] != list(range(start, start + n)):
                    raise ValueError((key, "missing or misaligned seed"))
                total += n
                stats = summarize(runs)
                for record in by_run[key]:
                    if record["split"] != split:
                        raise ValueError((key, "incorrect mapping"))
                    for field, value in stats.items():
                        stored = decode(record[field])
                        if not equal(value, stored):
                            raise ValueError((key, field, value, stored))
                counts[key] = np.array([[r["Q"], r["L"]] for r in runs], dtype=np.int64)
        if total != expected:
            raise ValueError((split, total, expected))
        print(f"{file.name}: {total:,} records checked", flush=True)
    if by_run.keys() != counts.keys():
        raise ValueError("incomplete logical mapping")
    print(f"{len(counts):,} physical and {len(index):,} logical cells checked", flush=True)
    comparisons = inference(index, counts, out)
    for name in ("paired_inference.csv", "two_way_seed_shift.csv", "individual_fits_two_way_absolute.csv"):
        compare_table(out / name, TAB / name)
    valid = sum(item["p"] is not None for item in comparisons)
    print(f"Exact paired tests and Holm adjustment: {valid} defined, {len(comparisons)-valid} undefined", flush=True)


def check_routes(out):
    rows = read(BENCH / "e6_causal_shift_counts.csv.gz")
    counts = Counter()
    for r in rows:
        counts[tuple(r[k] for k in ("batch", "condition", "regime", "policy", "permutation"))] += 1
    if len(counts) != 432 or set(counts.values()) != {200}:
        raise ValueError("wrong routing dimensions")
    causal(rows, out)
    for name in ("e6_causal_paired.csv", "e6_causal_summary.csv"):
        compare_table(out / name, BENCH / name)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with Python assertions enabled")
    print(verify(), flush=True)
    with TemporaryDirectory() as scratch:
        check_routes(Path(scratch))
        check_production(Path(scratch))
