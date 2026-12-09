# Price-Conditioned Reinforcement Learning and Virtual-Queue Control for Irreversible Inspection Commitment in Selective Battery-Module Assembly

This repository contains the complete replication package, mathematical verification certificates, trained five-seed neural controllers, summary statistical ledgers, editable figure sources, and Online Resource 1 accompanying the manuscript:

> **Price-Conditioned Reinforcement Learning and Virtual-Queue Control for Irreversible Inspection Commitment in Selective Battery-Module Assembly**  
> Zixi Wang and Weimin Wu  
> *The State Key Laboratory of Industrial Control Technology, Institute of Cyber-Systems and Control, Zhejiang University, Hangzhou 310027, China*  
> Submitted to the *Journal of Intelligent Manufacturing* (JIMS)

## Repository Structure

| Path | Contents |
|---|---|
| `certificates/theorem3_balanced_limit/` | Exact rational-interval verifiers and outputs for Theorem 3 (`coefficient/`, `classification/`, Python sources) |
| `certificates/theorem6_mpfr/` | Standalone C++17 / 128-bit MPFR directed-rounding verifier (`cert_thm6_mpfr.cpp`, `run_verify.sh`) and archived 320-bin enclosures (`thm6_first.json`, `thm6_second.json`) |
| `certificates/theorem7_directed/` | Standalone C++17 directed-rounding multi-resource fluid ceiling verifier (`src/tight_directed.cpp`, `run_verify.sh`) and all 54 verified endpoints (`thm7.json`) |
| `data/tables/` | All 23 verified summary, statistical inference, ablation, capacity-scaling, Pareto-cloud, two-way resampling, and batch=1 latency ledgers (552 preregistered Holm-corrected contrasts, 800,000 timed calls) |
| `data/benchmarks/` | Single-order (`e1_single_order.csv`), finite-budget paradox (`budget_norm.csv`), incoming lot-drift (`e3b_lot_drift_counts.csv`), E6-Causal four-slot routing (`e6_causal_paired.csv`), fluid ceiling (`fluid_bounds.json`), and historical holdout (`holdout_summary.csv`) benchmarks |
| `data/RAW_SHIFTS_SHA256SUMS.txt` | SHA-256 manifest for the four complete compressed shift-level raw archives attached to GitHub Release `v1.0.0` (495,300 deduplicated physical shift/campaign rows) |
| `models/` | All 45 trained PyTorch checkpoints (9 training recipes × 5 paired seeds `1381, 2731, 4621, 6481, 8017`) and training metadata |
| `src/` | Core C++17, CUDA, and Python solvers, discrete-event selective-assembly cell simulator, `SP-LG-PPO` / `PPO-Lagrangian` / `A2C` trainers, event-time virtual-queue controller, exact rational Wilcoxon–Holm inference, and unit tests |
| `figures/` | Reproducible Blender 3D (`fig1_cell.blend`), editable native PowerPoint (`fig2_control_arch.pptx`, `fig4_training_pipeline.pptx`), and Matplotlib publication figure scripts |
| `scripts/generate_jims_tables.py` | Deterministic LaTeX table and verified-scalar macro generator reproducing all 6 main-text tables and 12 Online Resource tables |
| `supplementary/Online_Resource_1.pdf` | Complete 21-page Online Resource 1 (proofs of Theorems 1–7 and Proposition 1, Figures S1–S8, Tables S1–S12; submitted as `ESM_1.pdf`) |

## Raw Shift-Level Data (Release `v1.0.0`)

Because the locked confirmatory shift-level export (`F_shifts.csv.gz`, 105.64 MB) exceeds GitHub's 100 MB single-file git object limit, all four untouched compressed shift-level archives covering all **495,300** deduplicated physical shift/campaign rows are published as permanent assets on [Release `v1.0.0`](https://github.com/perceptie/price-conditioned-rl-selective-assembly/releases/tag/v1.0.0):

| Asset | Size | Coverage | SHA-256 |
|---|---:|---|---|
| `F_shifts.csv.gz` | 105.64 MB | Locked confirmatory split F (389,000 physical shift/campaign rows) | `efb8eb804642c582899b0128ad7c258abcc691d3e6b9fc42c3ac4a63762ff9e4` |
| `V_val_shifts.csv.gz` | 8.84 MB | Validation & static-price selection split V_val (55,500 physical rows) | `28f3616be5ebd2f7cd5b0b23138c693908899df397fc939d2defd2fdc33603fb` |
| `O_shifts.csv.gz` | 8.04 MB | Historical anchor split O (25,400 physical rows) | `d9825861744696f74aa4e5daf9c11e0112282e4e4d733ae52af4d89db95d2336` |
| `H_shifts.csv.gz` | 8.06 MB | Historical anchor split H (25,400 physical rows) | `798f5294096b1b81d45d3ee2c3a3c5739d57ade228897cb55d160676d5d12e5c` |

To download and verify the raw shift-level archives locally:

```bash
mkdir -p data/raw_shifts
gh release download v1.0.0 --repo perceptie/price-conditioned-rl-selective-assembly --dir data/raw_shifts
(cd data/raw_shifts && shasum -a 256 -c ../RAW_SHIFTS_SHA256SUMS.txt)
```

## Quickstart Verification

### 1. Verify Repository Integrity

```bash
shasum -a 256 -c SHA256SUMS
```

### 2. Re-Execute Mathematical Certificates (Linux with `g++`, `libmpfr-dev`, `libgmp-dev`)

```bash
# Theorem 6: 128-bit MPFR continuous-state reversal certificate (320 bins)
(cd certificates/theorem6_mpfr && bash run_verify.sh)

# Theorem 7: 54 directed-rounded multi-resource fluid ceiling endpoints
(cd certificates/theorem7_directed && bash run_verify.sh)

# Theorem 3: Exact rational balanced-limit coefficient & classification tests
pytest certificates/theorem3_balanced_limit/source/
```

### 3. Regenerate Manuscript Figures & LaTeX Tables

Requires Python 3.10+ with `numpy`, `pandas`, `matplotlib`, `scipy`, `pillow`, and `python-pptx`:

```bash
# Regenerate all main-text and Online Resource data figures into figures/out/
python3 figures/scripts/build_figs_main_data.py
python3 figures/scripts/build_figs_or_data.py

# Regenerate all 18 LaTeX tables and verified prose macros into generated_tables/
# (requires data/raw_shifts/F_shifts.csv.gz downloaded from Release v1.0.0 for exact signed-rank recomputation)
python3 scripts/generate_jims_tables.py
```

## Key Verified Results Summary

- **Closed-loop throughput (`data/tables/closed_loop.csv`, `data/tables/paired_inference.csv`):** Across 16 regimes on locked holdout $F$ ($n=200$ paired shifts/regime), zero-tuning `PD-SP-LG-PPO` achieves Holm-significant conforming throughput gains over the dynamic replacement tree `PD-SP-MASC` in **15/16 regimes** (mean $22.88$ vs. $21.93$ modules/480 s) and shows no Holm-significant throughput loss relative to validation-calibrated `Pooled-SP-LG-PPO` in **13/16 regimes**.
- **Causal routing (`data/benchmarks/e6_causal_paired.csv`):** Same-order four-slot capacity intervention on `sensor16` under `Pure-Zero-Price MASC` confirms strict route reversal under shared inspection capacity ($\Delta_{\text{int}} = +1.415$, 95% CI $[+1.135, +1.690]$ on fresh split $F$).
- **Real-time deployment (`data/tables/latency.csv`):** Across $800{,}000$ timed batch=1 decisions (0 parity mismatches, 0 calls $\ge 1{,}200$ ms), deployed 5-seed `PD-SP-LG-PPO` executes on a single CPU thread at **1.400 ms median** and **4.117 ms empirical p99** (0.343% of the 1.2 s inspection cycle, $3.24\times$ lower p99 than warm-cache C++17 `PD-SP-MASC`).

## License

Code, scripts, and certificates are released under the [MIT License](LICENSE). Datasets and supplementary materials are provided for academic research and reproducibility.
