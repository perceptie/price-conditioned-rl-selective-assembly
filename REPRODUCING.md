# Reproducing the analysis

The target is the evidence reported in the article and [Online Resource 1](supplementary/Online_Resource_1.pdf). Work from the root of a clean clone. Check `SHA256SUMS` before rebuilding anything. Keep Python assertions enabled. For original shifts, follow the [release instructions](README.md#raw-shifts). The order, campaign and paired checks use these downloads. The remaining checks below can run from the Git checkout.

## Environment

For the post hoc analyses and graphics we used Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1, Matplotlib 3.11.2, python-pptx 1.0.2 and Pillow 13.0.0. The CPU checks also used PyTorch 2.15.0 and psutil 7.2.2. These are replay versions. The original measurement conditions are recorded in `data/protocol/settings.json`. A suitable environment can be created with

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-replay.txt
```

For the editable diagrams, the export tools were Blender 5.2.2, LibreOffice 26.8.3.1 and Poppler 26.10.0. The [graphics commands](README.md#rebuild-the-figures) use the archived renderings by default. Exporters can change PDF metadata between runs. Compare page renders in addition to file hashes when checking a fresh export.

## From individual records to the reported effects

`scripts/verify_comparisons.py` checks all four release digests, counts and conservation identities. It uses the policy registry through the statistics code, which imports PyTorch. No fitting is performed. It groups 495,300 records into 3,309 distinct simulated cells and maps these to 3,492 analysis entries. Reusing one run in several comparisons does not increase the simulation count. It checks the paired estimates, signed ranks, Holm adjustment, both sets of crossed resampling results and the 108 routing contrasts. The implementation is shared with the analysis. Small signed-rank examples are also compared with exhaustive enumeration.

A five-fit average yield is undefined if one of the five fits shipped nothing. Nine whole-cell PPO conditions at budget 32 had this issue in sample F. Across these conditions, 9,222 of 10,000 resamples also had an undefined fit. A conditional interval based on the other 778 would describe a different population. Both affected columns are empty for these entries in `two_way_seed_shift.csv` and `individual_fits_two_way_absolute.csv`. The per-fit counts remain available. This convention does not affect the deployed ensemble comparisons.

The [recomputation commands](README.md#recompute-from-shift-records) write four post hoc tables from F. The inspection analysis uses 10,000 common draws of 200 shift indices (seed 20261213). The campaign analysis and cost curve resample 200 whole campaigns per arm in pairs (10,000 draws, seed 20261212). The departure bound uses the nine recorded 160 s segments and the single transfer server. It is deterministic. The location of saved order time and the contribution of terminations are two decompositions of the same total. The script also bounds the difference in the mean time of termination from campaign start, pooling all termination events in each arm. This is distinct from an individual order’s time in the system.

## Small CPU replays and tests

Run the standalone continuation simulation with NumPy and SciPy. It reconstructs the approximate policy on a 321-point grid, simulates continuous innovations after two readings, and checks each estimate and standard error in the lower panel of Table S1 against the archived CSV. The upper panel uses a separate interval calculation after one reading.

```sh
python3 -B scripts/replay_continuation.py
```

Build the CPU libraries with a C++17 compiler. This places four shared objects under `build/` and one at `src/ledger_v2.so`. Use a fresh checkout to avoid replacing another local build. CUDA is optional for these CPU checks. The CUDA-specific tests skip when it is unavailable.

```sh
python3 -B scripts/build_cpu_checks.py
python3 -B scripts/check_entry.py
python3 -B scripts/replay_actions.py
python3 -B scripts/replay_lots.py
(cd src && PYTHONPATH=. python3 -B -m unittest discover -s tests -v)
python3 -B src/test_statistics_frontier.py
```

The entry check runs all 45 individual fits at six allowances on the empty cell. It checks the change in installation eligibility between 25 and 26 readings and displays the whole-cell PPO ensemble scores at 32 and 64. These initial decisions are a diagnostic. At budget 32 the `inspection_accounting.py` script also checks the full-shift lower bound on readings consumed by terminated orders.

The action replay applies the saved ensemble and search tree to 20,000 fixed decision records from 6,585 distinct orders. An abandon decision here refers to a record. Repeated decisions for one order do not count as separate production losses. Both use the same archived records, drawn from the feedback tree. The code compares the number of changes, reads and abandonments and the two reading transition counts with `F_summary.json` across 36 price settings and three subgroups. The companion post hoc comparison uses each record's stored tree prices instead of a common test price. It prints action transition matrices before the horizon override. The comparison holds states fixed and does not estimate action frequencies under the network's own production histories. The search pass can take several minutes on a CPU.

The lot replay covers four offsets and four rules, with 200 lots of 40 orders per combination. It compares delivery and conformance counts for every lot with `data/benchmarks/e3b_lot_drift_counts.csv`.

## Numerical certificates

For Theorem 3 use the [rational certificate instructions](certificates/theorem3_balanced_limit/README.md). For Theorems 6 and 7 install C++17, MPFR 4.2.1 and GMP (tested with 6.3.0). If libraries are outside the linker search path, set `MPFR_PREFIX` and `GMP_PREFIX` to the respective installation prefixes. On macOS set both so the wrapper can locate and re-export the MPFR symbols. The code uses the public header declarations supplied in the certificate bundle.

```sh
python3 -B scripts/replay_certificates.py --theorem 6
python3 -B scripts/replay_certificates.py --theorem 7
```

The first command builds two executables, checks both JSON outputs byte for byte and checks the four endpoint inequalities. The second builds directed-rounding kernels, solves nine configurations and checks all 54 endpoints. Allow time for the numerical work. The wrapper verifies its input manifests and uses temporary output directories.

## Checking the archived training inputs and decision timings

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

### Training inputs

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

### Decision timings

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

### Provenance and limits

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
all frozen inputs and the original binaries. The standalone input verifier does not retrain
models, replay the simulator, rerun the benchmark, reconstruct its trace,
or recompute bootstrap intervals, cold-launch statistics or memory usage.
No claim of performance on a new host follows from the archived timings.
