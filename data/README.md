# Data dictionary

A run represents one simulated shift or an uninterrupted three-shift campaign. For a shift archive use `physical_key` and `seed` together with the sample. A run reused by two selection rules is counted once in the underlying file. In the production comparison, `Q` counts conforming modules, `L` completed welds, `A` arrivals and `Y` the conforming fraction among welds when defined. Throughput uses 480 s as its unit.

## Deployment and statistical tables

| File under [tables](tables/) | Contents |
|---|---|
| `closed_loop.csv` | Deployment on F (192 rows), O and H (132 each), and 480 individual-fit entries on F. Five of the 192 deployment entries on F reuse the same runs as another rule. |
| `paired_inference.csv` | 552 paired contrasts across seven comparison families and two endpoints. Families and endpoints are adjusted separately. Four tests have undefined statistics. |
| `ablation.csv` and `root_actions.csv` | Training variants and empty-cell first actions. The filter `source=V4` selects 270 current observations, with 24 each in `frozen_legacy` and `refit_legacy`. |
| `training_summary.csv` | Five starting fits and 45 final fits. Stable adapter labels replace hardware identifiers in the training and shared-load tables. |
| `two_way_seed_shift.csv` and `individual_fits_two_way_absolute.csv` | Resampling of five fits crossed with 200 runs. A missing five-fit yield mean also has a missing interval. The count of invalid draws is retained. |
| `action_priority.csv` | Two action price settings crossed with two dispatch price settings, on complete simulated shifts. |
| `calibration.csv` | Using or ignoring the reference readings in ref01 and ref11, 48 rows for 12 policies and two settings. In ref00 and ref10, `closed_loop.csv` uses correction. |
| `campaign_windows.csv` | Window-specific summaries for the continuous 1,440 s campaign. |
| `capacity.csv` | 216 rows for pallet and station changes at mean arrival gaps of 12 and 8 seconds. |
| `pareto_cloud.csv` | 1,936 rows for 120 fixed vectors plus feedback, two evaluators, four conditions and two samples. Exclude the `PD` row from fixed-grid counts. Zero-weld points have no yield. |
| `latency.csv` and `latency_shared_load.csv` | Sixteen configurations, each with 50,000 timed calls. Host timings exclude acquisition and actuation. The benchmark uses different repetitions for separate component timings. |

The validation sample (seeds 1000100–1000149) appears as `V4V` and `selected_on_V4V` in the historical schema. This sample is separate from the earlier validation range 845000–845049. [Section D](../supplementary/Online_Resource_1.pdf) identifies the samples used for each comparison.

Compressed ledgers under `tables/` cover engineering cells, disturbance intervals, exploratory pairs and price bands. The five JSON files there record completeness, chronology, load and integrity checks. The [public protocol extract](protocol/settings.json), [input descriptions](../REPRODUCING.md) and [analysis code](../scripts/) give the mapping to the reported evidence.

## Post hoc calculations

- [Inspection accounting](tables/inspection_accounting.csv) gives reads per weld, reads per shift, welds per shift, pooled yield and conforming output at four allowances and four controllers. It uses completed production readings even when an order is later terminated.
- [Campaign accounting](tables/campaign_accounting.csv) follows each arm across the three boundaries, with separate order-seconds waiting for a pallet and on a pallet. The same 200 paired campaigns are resampled together.
- [Departure bounds](tables/campaign_departures.csv) retain the seed-wise bounds on accumulated welds and terminations, total time saved, termination counts and a lower bound on the sum of fixed-price termination times. Average counts and sums before dividing to obtain the event-weighted time bound.
- [Break-even ratios](tables/campaign_tradeoff.csv) evaluate 101 assumed termination costs relative to the value of a conforming delivery. The experiment records no monetary costs.
- [Fixed decision records](fixed_states/F.json.gz) contain 20,000 states reached by the feedback tree. In the [price sweep](fixed_states/F_summary.json), `root` means the first slot has no readings on its current candidate. This includes 333 records after replacement. The empty-cell first-action check instead starts with a full budget. The post hoc replay reuses the recorded price of each state.

## Single-order and routing benchmarks

The [benchmark files](benchmarks/) include the two-slot studies (`budget_*.csv`, `j_*.csv`), finite-grid comparisons, order sequences and the continuous-innovation experiment (`continuous_mc.csv`). That experiment starts after two readings and uses a fitted continuation. Table S1 reports it separately from the one-reading certificate.

- `e1_single_order.csv` covers the norm, cell2 and cell4 cases. `e3b_lot_drift_counts.csv` records 200 lots of 40 orders for each rule and incoming mean shift.
- `e6_causal_shift_counts.csv.gz`, `e6_causal_summary.csv` and `e6_causal_paired.csv` supply the 108 routing contrasts. The routing study reuses the O, H and F seed ranges. The private version removes resource competition across all stations and pallets.
- `fluid_bounds.json` and `holdout_summary.csv` give historical aggregates. The former uses a three-fit ensemble. `seed_inventory.json` and `selected_prices.json` record ranges and validation choices.

## Raw shift archives

[Release paper-20261227](https://github.com/perceptie/price-conditioned-rl-selective-assembly/releases/tag/paper-20261227) preserves 495,300 distinct records. See [download and verification](../README.md#raw-shifts).

| Asset | Size | Description | SHA-256 |
|---|---:|---|---|
| `F_shifts.csv.gz` | 105.64 MiB | Locked confirmatory split F (389,000 physical shift/campaign rows) | `efb8eb804642c582899b0128ad7c258abcc691d3e6b9fc42c3ac4a63762ff9e4` |
| `V_val_shifts.csv.gz` | 8.84 MiB | Validation & static-price selection split V_val (55,500 physical rows) | `28f3616be5ebd2f7cd5b0b23138c693908899df397fc939d2defd2fdc33603fb` |
| `O_shifts.csv.gz` | 8.04 MiB | Historical anchor split O (25,400 physical rows) | `d9825861744696f74aa4e5daf9c11e0112282e4e4d733ae52af4d89db95d2336` |
| `H_shifts.csv.gz` | 8.06 MiB | Historical anchor split H (25,400 physical rows) | `798f5294096b1b81d45d3ee2c3a3c5739d57ade228897cb55d160676d5d12e5c` |
