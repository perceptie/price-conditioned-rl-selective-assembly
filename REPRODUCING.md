# Checking the archived training inputs and decision timings

Run the following command from the repository root with Python 3 and NumPy.
The check was exercised with Python 3.12.14 and NumPy 2.5.5. It reads local
files only. No PyTorch, GPU, compiler, shift downloads or network access are
needed. It hashes checkpoint bytes without unpickling them and loads the
numeric arrays with `allow_pickle=False`. A failed check exits nonzero.

```sh
python3 -B scripts/verify_inputs.py
```

Expected output for this archive

```text
Checkpoints: 5 warm starts, 45 linked final fits
Inputs: 18,633 teacher examples, 10,000 decision states
Timing: 16 configurations, 80 repeats, 800,000 timed decisions
Archived CPU comparisons: 6 policy settings, zero action differences
```

## Training inputs

The five files in `models/warm/cell_full_<seed>.pt` preserve the original
checkpoint bytes. Each seed has nine final fits in `models/`. The verifier
checks all 50 SHA-256 digests against the training records in
`data/protocol/settings.json`. It links each final fit to the corresponding
warm start by seed and `warm_sha256`, then checks the recorded training budget.
Eight recipes per seed use `models/metadata/<recipe>_<seed>.json`.
PPO-Lagrangian uses `models/training_curves/collector_<seed>.json.gz` and
counts optimized decisions. Warm-start curves remain in `data/warm/`.

For a separate training run, both `src/train_price_production.py` and
`src/train_cell_ppo_lag.py` accept `--warm-dir models/warm` from the repository
root. Direct `--out` to a fresh directory. These checkpoints allow the
initialization step to be inspected independently. The original 18,633 simulated demonstrations are in
`data/teacher/cell.npz`. The initialization entry point `src/stage1_cell.py`
resolves that bank relative to its own location. Each training run needs
its own clean working directory and compatible simulator libraries.

## Decision timings

The recorded input states are in `data/latency/trace.json.gz`. The verifier
checks the digest of the entire trace before processing the arrays.
Each row of `data/tables/latency.csv` identifies one folder under
`data/latency/`. Join the fields `engine`, `pricing`, `backend`, `models` and
`native_cold_cache` with underscores, preserving case. Each folder contains
five original losslessly compressed NPZ files numbered 0 through 4. The
filename uses `cuda` for either GPU. The folder identifies the GPU model.

Each repeat supplies 10,000 timed calls after 1,000 warm-up calls. The
verifier pools the five `total_ns` vectors per row, takes the linear 0.50,
0.95 and 0.99 quantiles and divides by 1,000 to obtain microseconds. It also
checks per-process quantiles, maxima, counts at or above 1,200 ms and the
component medians. The absolute tolerance for reported microsecond values
is 1e-9 µs, with zero relative tolerance.

- `gate_ns`, `score_ns` and `dispatch_pd_ns` come from a separate instrumented
  pass. Their sum need not equal `total_ns`. The CUDA event vector
  `device_ns` is empty on CPU.
- `action`, `priority` and the three-column `station_price` follow trace order.
  The verifier aligns each repeat to CPU repeat 0 with the same engine,
  pricing and model count and the normal cache setting. It checks actions and
  prices for exact equality and compares the maximum absolute priority
  difference to the recorded value. This compares saved outputs only.
- The 16 rows include 14 primary configurations and two extra tree-cache
  conditions. The latter reuse the corresponding cold-process measurements.
  The 140 cold launches are separate from the 800,000 timed decisions.

## Provenance and limits

`data/protocol/settings.json` is a public extract. Its `sources` object records
SHA-256 digests of the original confirmation lock, timing amendment,
archive manifest, decision trace and timing table. The lock digest and UTC
timestamp are cross-checked against `data/tables/F_chronology.json`. During
packaging, each warm checkpoint and each NPZ was checked against the
upstream manifest before copying. The NPZ digests in `data/latency/SHA256SUMS`
use names relative to that directory. The two entries in
`data/protocol/SHA256SUMS` use names relative to the repository root.

The lock supplies the controllers, bootstrap, diagnostic, selection rule,
training records and timing design. Each split pair is the first seed and
the count. The validation split is labeled `validation` here and identified
by seeds 1000100–1000149. The selection-data sentence uses that same public
label. The timing amendment records the shared-host conditions, thread and
repeat counts, and historical code digests. External workloads were allowed.
In the current training and shared-load CSV tables, stable adapter labels
replace GPU UUIDs. This preserves per-device grouping, model names and
all reported measurements. Earlier releases and Git history are unchanged.
The original host identifiers, operational messages and filesystem inventory
are excluded. Historical code digests refer to the measurement environment.

The extract supports consistency checks against the included records.
Verifying the original lock in full would require the original manifest,
all frozen inputs and the original binaries. This check does not retrain
models, replay the simulator, rerun the benchmark, reconstruct its trace,
or recompute bootstrap intervals, cold-launch statistics or memory usage.
No claim of performance on a new host follows from the archived timings.
