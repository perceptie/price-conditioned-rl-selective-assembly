# Pricing shared inspection time in selective assembly with irreversible installation

[Zixi Wang](https://orcid.org/0009-0005-0050-1598) and [Weimin Wu](https://orcid.org/0000-0002-1958-1920) · Zhejiang University

Installing a component fixes how precisely its contribution to the finished assembly is known. A shared probe can improve that precision for one order only by spending time that another order may need. We study this allocation problem using mathematical analysis and discrete-event simulation.

[Online Resource 1](supplementary/Online_Resource_1.pdf) contains the proofs, numerical certificates, experimental details, ten figures and sixteen tables. [Reproduction notes](REPRODUCING.md) distinguish fresh calculations from checks on the recorded runs. The battery assembly example is simulated.

[Data dictionary](data/README.md) · [Model guide](models/README.md) · [Text descriptions of all figures](figures/README.md) · [Print figures](figures/pdf/)

Release tag for this paper: `paper-20261227`.

## Interpreting the comparisons

| Decision | Evidence from the simulated cell |
|---|---|
| How much time to spend on inspection | Raising the allowance from 16 to 64 readings per order took the unpriced neural policy from 93.74% to 99.95% yield. [Conforming output](data/tables/inspection_accounting.csv) fell from 25.00 to 9.37 modules per 480 s. |
| How to use a station price | With the same feedback rule, the frozen neural ensemble averaged more conforming modules than the search tree in all 16 conditions. [Paired tests](data/tables/paired_inference.csv) resolved 15 of the differences after Holm adjustment, with 200 paired simulations per condition. |
| How to set prices for that ensemble | A fixed vector selected on validation data gave 23.18 modules per 480 s against 22.88 with feedback, averaging conditions equally. Three comparisons favored fixed pricing after adjustment. The other 13 were unresolved. |
| How to value the queue | Feedback saved 15,295 order-seconds over three shifts, 98.75% of them in the queue for pallets. It terminated 4.140 more orders and delivered 3.445 fewer conforming modules. [Window analysis](data/tables/campaign_accounting.csv), [departure bounds](data/tables/campaign_departures.csv) and [cost thresholds](data/tables/campaign_tradeoff.csv) are post hoc calculations on the same 200 campaign pairs. |

The [deployment results](data/tables/closed_loop.csv) and [price switches](data/tables/action_priority.csv) answer different questions. In the high-load 64-reading case, disabling prices at deployment for the ensemble trained with prices still gave 27.455 modules per 480 s. The gain over the unpriced training recipe therefore cannot be attributed to online feedback alone.

## Check the archive

From the repository root, use a Python environment with NumPy and either `shasum` or `sha256sum`.

```sh
shasum -a 256 -c SHA256SUMS
python3 -B scripts/verify_inputs.py
```

The verifier checks five starting checkpoints, 45 derived fits, 18,633 demonstrations, 10,000 input states and 800,000 recorded calls. The [latency table](data/tables/latency.csv) reports the measured host. It excludes physical sensing, communication and actuation.

## Raw shifts

The [raw data release](https://github.com/perceptie/price-conditioned-rl-selective-assembly/releases/tag/paper-20261227) contains the four unchanged compressed exports. The 495,300 records cover multiple evaluations with paired random streams. Use the sample and physical configuration key together with the seed to identify a run. A campaign is one run.

| Asset | Size | Coverage | SHA-256 |
|---|---:|---|---|
| `F_shifts.csv.gz` | 105.64 MiB | Locked confirmatory split F (389,000 shift or campaign records) | `efb8eb804642c582899b0128ad7c258abcc691d3e6b9fc42c3ac4a63762ff9e4` |
| `V_val_shifts.csv.gz` | 8.84 MiB | Price selection sample (55,500 records) | `28f3616be5ebd2f7cd5b0b23138c693908899df397fc939d2defd2fdc33603fb` |
| `O_shifts.csv.gz` | 8.04 MiB | Historical anchor split O (25,400 records) | `d9825861744696f74aa4e5daf9c11e0112282e4e4d733ae52af4d89db95d2336` |
| `H_shifts.csv.gz` | 8.06 MiB | Historical anchor split H (25,400 records) | `798f5294096b1b81d45d3ee2c3a3c5739d57ade228897cb55d160676d5d12e5c` |

To download and verify the raw shift-level archives locally, run the commands below.

```bash
mkdir -p data/raw_shifts
gh release download paper-20261227 --repo perceptie/price-conditioned-rl-selective-assembly --dir data/raw_shifts
(cd data/raw_shifts && shasum -a 256 -c ../RAW_SHIFTS_SHA256SUMS.txt)
```

## Recompute from shift records

Use a fresh clone and the four verified files above. The first command checks the paired results and the separate routing experiment in temporary storage. The next four commands regenerate their namesake CSVs under `data/tables/`. The table generator reads these files and the original experiment archives.

```sh
python3 -B scripts/verify_comparisons.py
python3 -B scripts/inspection_accounting.py
python3 -B scripts/campaign_accounting.py
python3 -B scripts/campaign_departures.py
python3 -B scripts/campaign_tradeoff.py
python3 -B scripts/generate_jims_tables.py
```

Expect six main tables, sixteen supplementary tables and a macro file under `generated_tables/`. The [comparison ledger](data/tables/paired_inference.csv) contains 552 planned contrasts. Four tests are undefined. Yield intervals use the conforming fraction pooled over completed welds. The yield signed-rank test compares within-run fractions only for paired runs with at least one completed weld in every arm. If one of the five fits produces no welds across its runs, the mean of their yields and its interval are omitted. A run with welds but no conforming modules has yield zero.

## Rebuild the figures

```sh
python3 -B figures/scripts/build_figs_main_data.py
python3 -B figures/scripts/build_figs_or_data.py
python3 -B figures/scripts/build_figs_pptx.py
```

The scripts write PDF, PNG and SVG files for F1–F10 and S1–S10 under `figures/out/`. [F1](figures/src/F1.pptx), [F4](figures/src/F4.pptx) and [F5](figures/src/F5.pptx) use grouped, editable PowerPoint shapes. The generator puts new presentations in `figures/out/editable/`. It uses LibreOffice (`soffice`), Poppler (`pdftoppm` and `pdftocairo`) and the [seven supplied renders](figures/renders/). For the closest font match use Arial.

The [Blender scene](figures/src/fig1_cell.blend) is an illustration of the modeled resources. To rebuild its geometry and renders in `figures/out/scene/`, then use them in the editable figures, run the following commands.

```sh
blender --background --factory-startup --python-exit-code 1 --python figures/scripts/build_fig1_blender.py
python3 -B figures/scripts/build_figs_pptx.py --rendered
```

## Numerical and behavioral checks

- [Theorem 3](certificates/theorem3_balanced_limit/README.md) uses rational intervals for limiting coefficients. `python3 -B scripts/replay_certificates.py` builds and checks the separate Theorem 6 and 7 certificates in a temporary directory with C++17, MPFR and GMP.
- [Reproduction notes](REPRODUCING.md) give commands for the two-read continuation experiment, the 3,200-lot drift experiment, the 270 entry actions of individual fits and both evaluators on 20,000 fixed states. These checks use the [sources](src/README.md) and frozen data. They require no model retraining.
- [Routing](data/benchmarks/) compares shared service with private service across resources. The zero-price tree in sensor16 had a shared-minus-private interaction of +1.035 [0.775, 1.300] in sample F. The shared contrast alone was unresolved. The estimate +1.415 belongs to sample H.
- The [fixed-price grid](data/tables/pareto_cloud.csv) records two dominance definitions. Figure S9 and Table S11 compare fixed points within the grid. Feedback is shown separately.

## License

Code, scripts and certificates are released under the [MIT License](LICENSE). Datasets and supplementary materials are provided for academic research and reproducibility.
