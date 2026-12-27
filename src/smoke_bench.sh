#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
path=results/verification/latency
mkdir -p "$path"
trace="$path/development_states.json.gz"
"$PY" src/bench_decision.py --trace "$trace" --collect 1000 --smoke
pids=()
older=$("$PY" src/gpu_devices.py 7.5 --field index)
newer=$("$PY" src/gpu_devices.py 8.9 --field index)
for lane in cpu "$older" "$newer"; do
  (
    device=cpu
    if [[ $lane != cpu ]]; then
      export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$lane" --query-gpu=uuid --format=csv,noheader);device=cuda
    else export CUDA_VISIBLE_DEVICES=""; fi
    for pricing in pd static; do
      if [[ $lane == cpu ]]; then "$PY" src/bench_decision.py --trace "$trace" --engine MASC --pricing "$pricing" --out "$path/$lane"; fi
      for models in 1 5; do
        "$PY" src/bench_decision.py --trace "$trace" --engine LG-PPO --pricing "$pricing" --models "$models" --device "$device" --weights results/verification/fixtures --out "$path/$lane"
      done
    done
  ) >"$path/$lane.log" 2>&1 & pids+=("$!")
done
rc=0; for pid in "${pids[@]}"; do wait "$pid" || rc=1; done; exit "$rc"
