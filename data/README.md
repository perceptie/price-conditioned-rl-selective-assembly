# Data Dictionary

## 1. Summary & Statistical Ledgers (`data/tables/`)

- `closed_loop.csv` contains deployment results for F (192 rows) and historical O and H samples (132 each). F alone includes 480 individual-fit rows for six policies, five seeds and 16 conditions.
- `paired_inference.csv`: All **552** paired contrasts specified in the locked protocol across 7 Holm-corrected hypothesis families (`J2_primary`, `J2_secondary`, `J2_factorial`, `J2_reference`, `J2a_recipe`, `J2a_cross`, `J3_capacity`) for endpoints $Q$ and $Y$.
- `ablation.csv`: Price-conditioning and training-stabilization ablations across 6 training recipes (`full`, `no_switch`, `old_sampler`, `no_anchor`, `no_curriculum`, `price_blind`).
- `action_priority.csv`: $2 \times 2$ closed-loop decomposition of action-side vs. priority-side shadow pricing.
- `calibration.csv` compares using and ignoring reference readings in ref01 and ref11 (48 rows for 12 policies and two settings). The ref00 and ref10 results in `closed_loop.csv` use correction.
- `campaign_windows.csv`: Window-by-window breakdown of the continuous 1,440 s three-shift `campaign` (`W1`–`W3`).
- `capacity.csv`: Full 216-row capacity-scaling ledger ($P \in \{2,3,4\}$, station counts $(c_I,c_T,c_W)$, arrival gaps 12 s / 8 s).
- `pareto_cloud.csv`: Full 1,936-row empirical five-objective Pareto cloud (120 static 3D grid prices + dynamic `PD-Online` across `SP-LG-PPO` and `SP-MASC` on splits $V_{\mathrm{val}}$ and $F$).
- `root_actions.csv`: Zero-price root action audits across all five-seed models (`source="V4"`) and historical three-seed reference models (`source="frozen_legacy"` and `source="refit_legacy"`).
- `training_summary.csv` reports five starting fits and 45 final fits. Stable adapter labels replace the hardware identifiers in the training and shared-load tables.
- `two_way_seed_shift.csv` & `individual_fits_two_way_absolute.csv`: Two-way (seed $\times$ shift) bootstrap intervals separating training-seed variance from shift variance.
- `latency.csv` & `latency_shared_load.csv`: Complete 16-row batch=1 end-to-end decision latency audit (50,000 timed calls/row = 800,000 total calls), peak RSS, GPU VRAM, and 440 shared-host load snapshots.
- `all_engineering_cells.csv.gz`, `disturbance_intervals.csv.gz`, `exploratory_pairs.csv.gz`, `price_bands.csv.gz`: Compressed detailed time-bin, disturbance-interval, exploratory, and shadow-price band ledgers.
- `completeness.json`, `F_chronology.json`, `J5_shared_host_audit.json`, `independent_physical_audit.json`, `independent_inference_audit.json`: Automated integrity, lock-chronology, and conservation audit logs.

> **Schema Note:** To preserve byte-exact provenance of the frozen experimental CSV exports, validation split $V_{\mathrm{val}}$ (seed IDs `1000100–1000149`, distinct from historical validation split $V$ = `845000–845049`) appears under the compact column key `V4V` (and column `selected_on_V4V` in `pareto_cloud.csv`). In `root_actions.csv`, filtering the `source` column by `V4` returns 270 rows. The `frozen_legacy` and `refit_legacy` groups each contain 24 rows.

- [Campaign accounting](tables/campaign_accounting.csv) gives three windows and the campaign total. The same 200 paired campaigns are resampled together in each draw.
- [Fixed states](fixed_states/F.json.gz) contains 20,000 simulated records collected under the feedback tree. In [the summary](fixed_states/F_summary.json), `root` means the current candidate in the first slot has no readings. This includes 333 post-replacement states. The separate root-action audit uses a full budget.
- [Training inputs and timing data](../REPRODUCING.md) describes the teacher bank, models, protocol extract, decision states and per-process arrays.

## 2. Theoretical & Single-Order Benchmarks (`data/benchmarks/`)

- `budget_norm.csv`, `budget_cell2.csv`, `b1*.csv`, `b2_*.json`, `c1_reach91.json`, `continuous_mc.csv`, `construction.csv`, `decouple_refine.csv`, `j_extended.csv`, `j_tail.csv`, `scaling.csv`, `sequence.csv`: Finite-budget inspection paradox, single-order DP, continuous Monte Carlo, and reachability benchmarks.
- `e1_single_order.csv`: Single-order E1 benchmark across `norm`, `cell2`, and `cell4`.
- `e3b_lot_drift_counts.csv`: Incoming lot-mean drift study (`norm4`, $B=8$, 200 lots $\times$ 40 orders/cell).
- `e6_causal_paired.csv`, `e6_causal_summary.csv`, `e6_causal_shift_counts.csv.gz`: Complete 108-contrast E6-Causal four-slot routing study across splits $O$, $H$, and $F$.
- `fluid_bounds.json` & `holdout_summary.csv`: Multi-resource fluid ceiling comparisons ($P=3, 6, 12$) and overload dual-collapse anchor summary.
- `seed_inventory.json` & `selected_prices.json`: Non-overlapping seed inventory across all splits and validation-selected static prices.

## 3. Raw Shift-Level Exports (GitHub Release `v1.0.0`)

All 495,300 unique physical shift/campaign rows are hosted unmodified on Release `v1.0.0`:

| Asset | Size | Description | SHA-256 |
|---|---:|---|---|
| `F_shifts.csv.gz` | 105.64 MB | Locked confirmatory split F (389,000 physical shift/campaign rows) | `efb8eb804642c582899b0128ad7c258abcc691d3e6b9fc42c3ac4a63762ff9e4` |
| `V_val_shifts.csv.gz` | 8.84 MB | Validation & static-price selection split V_val (55,500 physical rows) | `28f3616be5ebd2f7cd5b0b23138c693908899df397fc939d2defd2fdc33603fb` |
| `O_shifts.csv.gz` | 8.04 MB | Historical anchor split O (25,400 physical rows) | `d9825861744696f74aa4e5daf9c11e0112282e4e4d733ae52af4d89db95d2336` |
| `H_shifts.csv.gz` | 8.06 MB | Historical anchor split H (25,400 physical rows) | `798f5294096b1b81d45d3ee2c3a3c5739d57ade228897cb55d160676d5d12e5c` |
