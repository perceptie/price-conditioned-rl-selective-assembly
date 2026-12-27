# Source map

The [replay instructions](../REPRODUCING.md) give the supported commands from a fresh clone. Some files retain the identifiers from the original experiments so that scripts can read the unchanged histories. A model, a trained seed and a feedback rule describe different parts of a controller.

| Question | Main implementation |
|---|---|
| What changes when a component is installed? | `core_model.py`, `fast_belief.py`, `invariant_belief.py` and `boundary.py` implement the belief state and probability tests. `ledger_v2.cu` and `ledger_kernel.cu` include CPU paths. |
| How is the production cell simulated? | `ariac_cell_sim.py`, `cell_jims.py`, `jims_environment.py`, `shifts.py` and `hetero_rev1.py` cover resource state, shift records and routing. |
| How are orders scored? | `masc_value.py`, `solvers.py`, `sp_tree_v2.cpp`, `replacement_tree.cpp`, `hetero_tree.cpp` and `native_backend.py` implement search and its kernels. |
| How are the policies trained? | `stage1_cell.py` initializes with demonstrations. `train_price_production.py` and `train_cell_ppo_lag.py` implement the subsequent training alternatives. `lg_ppo.py` provides policy code. |
| How are prices used in production? | `policy_registry.py` loads trained fits and handles the distinct action and priority options. `pd_controller_v4.py` implements feedback. |
| How are outcomes compared? | `jims_statistics.py`, `jims_inference.py`, `statistics_exact.py` and `stats_jims.py` handle aggregation and paired inference. `r6_statistics.py` handles the private and shared routing study. `frontier_summary.py` summarizes the fixed grid. |
| What does a decision time cover? | `jims_latency.py`, `jims_latency_shared.py`, `bench_jims_production.py` and `bench_decision.py` define the recorded timing paths. |
| Which smaller experiments can be rerun? | `benchmarks/reversal.py` and `benchmarks/continuous_mc.py` give the two-read comparison in Table S1. `benchmarks/lot_control.py` and `benchmarks/lot_shift.py` implement the rules in Table S3. |
| Which checks can be run locally? | `tests/` contains the simulator and solver tests. `test_statistics_frontier.py` covers resampling, missing yields and the price frontier. The analysis entry points are in [scripts](../scripts/). |

The C++ and CUDA kernels are distributed as source files. Original production drivers may require their original hardware, directory layout and protocol files. The CPU replay commands in this repository build libraries for a specified subset of checks. The archived inputs, trained weights and timing vectors are separately verifiable.

The historical entry points `core_probes.sh prepare` and `r2_e1.py` accept `PROBE_SOURCE_DIR` and `SIIC_MODEL_FOLDER` respectively. They depend on development material outside this deposit (earlier probe sources or E1 models). They are not prerequisites for any of the [replay commands](../REPRODUCING.md). For the lower panel of Table S1, use [the dedicated replay](../scripts/replay_continuation.py). The fixture generator `j0_fixtures.py` reads the included demonstration bank. The public shared-load table labels the count of competing processes as `other_study_processes`.
