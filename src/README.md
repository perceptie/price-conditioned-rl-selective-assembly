# Source Code Overview

- **Discrete-event selective-assembly cell simulator:** `cell.py`, `cell_jims.py`, `ariac_cell_sim.py`, `shifts.py`, `jims_environment.py`, `hetero_base.py`, `hetero_rev1.py`
- **C++17 & CUDA native kernels:** `sp_tree_v2.cpp`, `replacement_tree.cpp`, `hetero_tree.cpp`, `bellman_kernel.cpp`, `jims_frontier.cpp`, `ledger_kernel.cu`, `ledger_v2.cu`, `native_backend.py`
- **Belief ledger & analytical solvers:** `core_model.py`, `fast_belief.py`, `invariant_belief.py`, `invariant_cuda.py`, `boundary.py`, `elp_dp.py`, `masc_value.py`, `solvers.py`, `teacher_bank.py`
- **Shadow-priced RL training & virtual-queue control:** `lg_ppo.py`, `stage1_cell.py`, `train_price.py`, `train_price_production.py`, `train_cell_ppo_lag.py`, `pd_controller.py`, `pd_controller_v4.py`, `control.py`, `policy_registry.py`
- **Evaluation, latency profiling & exact rational inference:** `evaluate.py`, `bench_decision.py`, `bench_jims_production.py`, `jims_latency.py`, `jims_latency_shared.py`, `jims_inference.py`, `jims_statistics.py`, `statistics_exact.py`, `stats_jims.py`, `r6_statistics.py`, `frontier.py`, `frontier_summary.py`
- **Verification & unit tests:** `tests/test_core.py`, `tests/test_causality.py`, `tests/test_solvers.py`, `tests/test_cuda_env.py`, `tests/test_round_two.py`, `j0_cell.py`, `j0_protocol_tests.py`, `gate_parity.py`
