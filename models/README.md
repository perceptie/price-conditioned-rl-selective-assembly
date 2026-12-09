# Trained Neural Controller Checkpoints

This directory contains all **45** PyTorch model checkpoints (`.pt`) trained across 5 paired random seeds (`1381`, `2731`, `4621`, `6481`, `8017`) and 9 training recipes:

| Prefix | Count | Description |
|---|---:|---|
| `full_<seed>.pt` | 5 | **Deployed `SP-LG-PPO`** (3D $\Gamma$-cube, intra-order switching, 720-update curriculum ramp, 0.05 zero-price teacher anchor) |
| `no_switch_<seed>.pt` | 5 | Ablation without intra-order price switching |
| `old_sampler_<seed>.pt` | 5 | Ablation using legacy 1D-biased price sampling |
| `no_anchor_<seed>.pt` | 5 | Ablation without zero-price teacher cross-entropy anchor |
| `no_curriculum_<seed>.pt` | 5 | Ablation without 720-update price-scale ramp |
| `price_blind_<seed>.pt` | 5 | Ablation omitting the 4 operational fee features from policy observations |
| `lg_<seed>.pt` | 5 | Unpriced `LG-PPO-EqBudget` baseline |
| `a2c_<seed>.pt` | 5 | Synchronous `A2C` unpriced baseline |
| `lag_<seed>.pt` | 5 | Full-cell shift-trained `PPO-Lagrangian` baseline |

Per-run training metadata JSONs are stored in `models/metadata/`.
Compressed per-update training curves (`.csv.gz` and `collector_*.json.gz`) used to reproduce Online Resource Figure S4 are stored in `models/training_curves/`.
