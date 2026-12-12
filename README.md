# When is one more measurement worth the wait? Pricing shared inspection in selective battery module assembly

[Zixi Wang](https://orcid.org/0009-0005-0050-1598) and [Weimin Wu](https://orcid.org/0000-0002-1958-1920) · Zhejiang University

A probe can measure a component until the robot installs it. Its uncertainty then stays with the module. What is one more reading worth when another pallet is waiting?

This repository accompanies a simulation and mathematical study prepared for the *Journal of Intelligent Manufacturing*. The [supplement](supplementary/Online_Resource_1.pdf) includes the proofs, numerical certificates and supporting experiments. [Reproduction notes](REPRODUCING.md) describe the training inputs, archived timing traces and limits of replay.

## Three comparisons to start with

- **Use of prices.** In 200 paired replications per condition the frozen neural ensemble with feedback produced more conforming modules than the tree using the same pricing rule in 15 of 16 conditions after Holm adjustment. See [operating results](data/tables/closed_loop.csv) and [paired tests](data/tables/paired_inference.csv).
- **Choice of prices.** The validated pooled price produced 23.18 conforming modules per 480 seconds, averaged over 16 conditions, against 22.88 with feedback. Fixed pricing won three comparisons. The remaining 13 were unresolved.
- **Orders left waiting.** In the third window of a continuous campaign, mean work in process was 14.22 with feedback and 38.38 with the pooled price. Feedback terminated more orders earlier. The [window analysis](data/tables/campaign_accounting.csv) reconstructs all three windows from the original simulation snapshots. Its exploratory intervals resample whole campaigns.

## Check the archive

Use Python 3.12 with NumPy, pandas, Matplotlib and python-pptx for the analysis and figure scripts. The following checks need only NumPy and the files in this repository.

```sh
shasum -a 256 -c SHA256SUMS
python3 -B scripts/verify_inputs.py
```

The verifier checks five starting checkpoints, 45 derived fits, 18,633 demonstrations, 10,000 input states and 800,000 recorded calls. CPU ensemble latency at batch size one was 1.400 ms at the median and 4.117 ms at the 99th percentile on the measured host. See [the complete table](data/tables/latency.csv).

## Raw shifts

The [original release](https://github.com/perceptie/price-conditioned-rl-selective-assembly/releases/tag/v1.0.0) contains the four unchanged compressed exports. The 495,300 records cover multiple evaluations with paired random streams. Use the sample and physical configuration key together with the seed to identify a run. A campaign is one run.

| Asset | Size | Coverage | SHA-256 |
|---|---:|---|---|
| `F_shifts.csv.gz` | 105.64 MB | Locked confirmatory split F (389,000 shift or campaign records) | `efb8eb804642c582899b0128ad7c258abcc691d3e6b9fc42c3ac4a63762ff9e4` |
| `V_val_shifts.csv.gz` | 8.84 MB | Price selection sample (55,500 records) | `28f3616be5ebd2f7cd5b0b23138c693908899df397fc939d2defd2fdc33603fb` |
| `O_shifts.csv.gz` | 8.04 MB | Historical anchor split O (25,400 records) | `d9825861744696f74aa4e5daf9c11e0112282e4e4d733ae52af4d89db95d2336` |
| `H_shifts.csv.gz` | 8.06 MB | Historical anchor split H (25,400 records) | `798f5294096b1b81d45d3ee2c3a3c5739d57ade228897cb55d160676d5d12e5c` |

To download and verify the raw shift-level archives locally, run the commands below.

```bash
mkdir -p data/raw_shifts
gh release download v1.0.0 --repo perceptie/price-conditioned-rl-selective-assembly --dir data/raw_shifts
(cd data/raw_shifts && shasum -a 256 -c ../RAW_SHIFTS_SHA256SUMS.txt)
```

## Rebuild the analyses

After downloading the raw shifts, run the following from the repository root. The campaign analysis and the exact signed-rank direction checks read `F_shifts.csv.gz`. The remaining panels use archived counts, tables, training curves and benchmark outputs. The source tables retain the original variable names and experiment identifiers.

```sh
python3 scripts/campaign_accounting.py
python3 scripts/generate_jims_tables.py
python3 figures/scripts/build_figs_main_data.py
python3 figures/scripts/build_figs_or_data.py
python3 figures/scripts/build_figs_pptx.py
```

The table generator writes five main tables, fourteen supplementary tables and a macro file to `generated_tables/`. The plotting scripts save PDF, PNG and SVG copies of F1–F8 and S1–S10 in `figures/out/`. For the closest font match use Arial. Substituting fonts or changing graphics libraries may affect layout.

The [editable workflow](figures/src/F3.pptx) uses native PowerPoint shapes. The generator writes its editable copy to `figures/out/F3.pptx`, leaving the archived source unchanged. Its exporter requires LibreOffice (`soffice`) and Poppler (`pdftoppm`, `pdftocairo`). The first panel uses the three supplied [scene renders](figures/renders/) and [Blender project](figures/src/fig1_cell.blend). To recreate the scene and the two detail views in an expendable copy, run the following commands. The first command replaces the scene and renders in that copy.

```sh
blender --background --factory-startup --python-exit-code 1 --python figures/scripts/build_fig1_blender.py
python3 figures/scripts/build_figs_main_data.py F1
```

## Mathematical checks

The [balanced-limit certificate](certificates/theorem3_balanced_limit/README.md) uses rational intervals. Run its tests with pytest. The remaining scripts target Linux with a C++17 compiler, GNU coreutils, MPFR 4.2.1 and GMP. Use a working copy for compiled checks.

```sh
python3 -m pytest certificates/theorem3_balanced_limit/source/
(cd certificates/theorem6_mpfr && bash run_verify.sh)
(cd certificates/theorem7_directed && bash run_verify.sh)
```

## What the data support

- [Single-order benchmarks and routing](data/benchmarks/) are separate from the homogeneous deployment comparison. For the zero-price tree in sensor16, the shared-minus-private routing interaction in sample F was +1.035 [0.775, 1.300]. The shared contrast on its own was unresolved. The estimate +1.415 belongs to sample H.
- The [estimation ledger](data/tables/paired_inference.csv) contains 552 planned contrasts, 548 with defined tests. Each yield interval uses pooled shipments. The signed-rank test uses shift fractions for pairs with shipments in every arm.
- The [static grid](data/tables/pareto_cloud.csv) records two dominance definitions. Figure S9 and Table S11 compare static points within their grid. The feedback controller is shown separately.
- [Source files](src/) include the simulator, training, control and inference code. Historical experiment drivers require compiled libraries, matching hardware and the original execution layout. A fresh training run or full replay of the original protocol lock has additional dependencies described in [REPRODUCING.md](REPRODUCING.md). The public protocol extract supports checking archived results.

## License

Code, scripts and certificates are released under the [MIT License](LICENSE). Datasets and supplementary materials are provided for academic research and reproducibility.
