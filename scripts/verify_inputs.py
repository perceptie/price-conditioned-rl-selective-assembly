"""Read-only checks of checkpoint provenance and archived decision timings."""
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
LATENCY = ROOT / "data/latency"
TABLES = ROOT / "data/tables"
PROTOCOL = ROOT / "data/protocol"
Q = (0.5, 0.95, 0.99)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_hash(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    require(actual == expected, f"{path.name}: SHA-256 mismatch ({actual})")


def read_json(path):
    return json.loads(path.read_bytes())


def manifest(path):
    entries = {}
    for line in path.read_text().splitlines():
        digest, name = line.split("  ")
        require(name not in entries, f"{name}: duplicate checksum")
        entries[name] = digest
    return entries


def check_models(records):
    fits = {(r["recipe"], r["seed"]): r for r in records}
    seeds = {seed for recipe, seed in fits if recipe == "warm"}
    recipes = {recipe for recipe, _ in fits}
    require(len(seeds) == 5 and len(recipes) == 10 and len(records) == len(fits) == 50,
            "Expected five warm starts and nine paired final fits per seed")
    for seed in sorted(seeds):
        warm_hash = fits["warm", seed]["sha256"]
        check_hash(MODELS / f"warm/cell_full_{seed}.pt", warm_hash)
        for recipe in sorted(recipes - {"warm"}):
            stem = f"{recipe}_{seed}"
            record = fits[recipe, seed]
            check_hash(MODELS / f"{stem}.pt", record["sha256"])
            if recipe == "lag":
                with gzip.open(MODELS / f"training_curves/collector_{seed}.json.gz") as f:
                    meta = json.load(f)
                budget = meta["optimized_decisions"]
            else:
                meta = read_json(MODELS / f"metadata/{stem}.json")
                require(meta["recipe"] == recipe, f"{stem}: recipe mismatch")
                budget = meta["transitions"]
            require(meta["seed"] == seed and meta["warm_sha256"] == warm_hash,
                    f"{stem}: seed or warm start mismatch")
            require(budget == record["updated_transitions"], f"{stem}: budget mismatch")
    print(f"Checkpoints: {len(seeds)} warm starts, {len(fits) - len(seeds)} linked final fits")


def check_arrays(path, n, gpu):
    fields = {"total_ns": "i8", "gate_ns": "i8", "score_ns": "i8",
              "dispatch_pd_ns": "i8", "device_ns": "f8", "action": "i1",
              "priority": "f8", "station_price": "f8"}
    with np.load(path, allow_pickle=False) as data:
        require(sorted(data.files) == sorted(fields), f"{path.name}: unexpected fields")
        arrays = {}
        for name, dtype in fields.items():
            values = data[name]
            shape = (n, 3) if name == "station_price" else (n,)
            if name == "device_ns" and not gpu:
                shape = (0,)
            require(values.shape == shape and values.dtype == np.dtype("<" + dtype)
                    and np.isfinite(values).all(), f"{path.name}: invalid {name}")
            if name.endswith("_ns"):
                require((values >= 0).all(), f"{path.name}: negative {name}")
            arrays[name] = values
    return arrays


def check_row(row, timing, pending, references):
    group = "_".join(row[k] for k in ("engine", "pricing", "backend", "models",
                                      "native_cold_cache"))
    gpu = row["backend"] != "cpu"
    device = "cuda" if gpu else "cpu"
    prefix = f"{row['engine']}_{row['pricing']}_{device}_{row['models']}"
    repeats, n = timing["independent_repeats"], timing["timed"]
    require(int(row["repeats"]) == repeats and int(row["timed_decisions"]) == repeats * n,
            f"{group}: unexpected counts")
    runs = []
    for i in range(repeats):
        rel = f"{group}/{prefix}_{i}.npz"
        require(rel in pending, f"{rel}: missing checksum or duplicate repeat")
        check_hash(LATENCY / rel, pending.pop(rel))
        runs.append(check_arrays(LATENCY / rel, n, gpu))

    # Align by trace position against the archived CPU run for the same policy.
    key = (row["engine"], row["pricing"], row["models"])
    if not gpu and row["native_cold_cache"] == "False":
        references[key] = runs[0]
    cpu = references[key]
    errors = []
    for run in runs:
        for name in ("action", "station_price"):
            require(np.array_equal(run[name], cpu[name]), f"{group}: {name} differs from CPU")
        errors.append(np.max(np.abs(run["priority"] - cpu["priority"])))
    require(int(row["parity_mismatches"]) == 0 and max(errors) == float(row["max_priority_error"]),
            f"{group}: parity summary mismatch")

    def compare(actual, expected, label):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9, equal_nan=False,
                                   err_msg=f"{group}: {label}")

    x = np.stack([r["total_ns"] for r in runs])
    compare(np.quantile(x, Q) / 1000,
            [float(row[k]) for k in ("median_us", "p95_us", "p99_us")], "pooled quantiles")
    compare(np.quantile(x, Q, axis=1).T / 1000,
            json.loads(row["per_process_quantiles_us"]), "per-process quantiles")
    compare(x.max() / 1000, float(row["maximum_us"]), "maximum")
    require(int((x >= 1_200_000_000).sum()) == int(row["measured_over_1200ms"]),
            f"{group}: inspection-cycle count mismatch")
    for key, column in (("gate_ns", "gate"), ("score_ns", "model"),
                        ("dispatch_pd_ns", "dispatch"), ("device_ns", "device")):
        value = row[column + "_median_us"]
        if key == "device_ns" and not gpu:
            require(not value, f"{group}: unexpected device median")
        else:
            compare(np.median([r[key] for r in runs]) / 1000, float(value), column)
    return x.size


def main():
    files = manifest(PROTOCOL / "SHA256SUMS")
    require(set(files) == {"data/protocol/settings.json", "data/latency/SHA256SUMS"},
            "Unexpected protocol manifest")
    for name, digest in files.items():
        check_hash(ROOT / name, digest)
    settings = read_json(PROTOCOL / "settings.json")
    sources = settings["sources"]
    chronology = read_json(TABLES / "F_chronology.json")
    require(chronology["protocol_sha256"] == sources["confirmation_lock_sha256"]
            and chronology["locked_at_utc"] == settings["locked_at_utc"], "Lock mismatch")
    check_models(settings["training"])
    trace = LATENCY / "trace.json.gz"
    check_hash(trace, sources["trace_sha256"])
    with gzip.open(trace) as f:
        records = json.load(f)
    require(len(records) == 10000 and all("order" in r and "price" in r for r in records),
            "Unexpected decision trace")
    bank = ROOT / "data/teacher/cell.npz"
    check_hash(bank, "0607ce071b91f921e86972bc111c64ce5093c32dbf3b12a7306c8351c841f2d9")
    with np.load(bank, allow_pickle=False) as examples:
        x, a, mask = (examples[k] for k in ("x", "a", "mask"))
        require(x.shape == (18633, 28) and a.shape == (18633,) and mask.shape == (18633, 5)
                and np.isfinite(x).all() and ((a >= 0) & (a < 5)).all() and mask[np.arange(len(a)), a].all(),
                "Malformed teacher inputs or illegal action")
    print("Inputs: 18,633 teacher examples, 10,000 decision states")
    timing = settings["timing"]
    amendment = settings["timing_amendment"]
    require(timing["independent_repeats"] == amendment["repeats_per_configuration"]
            and timing["timed"] == amendment["timed_calls_per_repeat"]
            and timing["extra_native_cold_cache_conditions"] == amendment["additional_native_cache_conditions"],
            "Inconsistent timing protocols")
    pending = manifest(LATENCY / "SHA256SUMS")
    repeats = len(pending)
    require(set(pending) == {p.relative_to(LATENCY).as_posix() for p in LATENCY.rglob("*.npz")},
            "Timing files differ from the manifest")
    table = TABLES / "latency.csv"
    check_hash(table, sources["latency_table_sha256"])
    with table.open(newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == timing["configurations"] + timing["extra_native_cold_cache_conditions"],
            "Unexpected configuration count")
    rows.sort(key=lambda r: (r["backend"] != "cpu", r["native_cold_cache"]))
    references = {}
    calls = sum(check_row(row, timing, pending, references) for row in rows)
    require(not pending, "Unmatched timing repeats")
    print(f"Timing: {len(rows)} configurations, {repeats} repeats, {calls:,} timed decisions")
    print(f"Archived CPU comparisons: {len(references)} policy settings, zero action differences")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, AssertionError) as error:
        sys.exit(f"Verification failed: {error}")
