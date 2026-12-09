#!/usr/bin/env bash
set -euo pipefail
bundle=$(cd "$(dirname "$0")" && pwd)
output=${1:-"$PWD/thm7_replay_log.json"}
output=$(realpath -m "$output")
(cd "$bundle" && sha256sum --quiet -c SHA256SUMS)
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
cd "$scratch"
mkdir -p build results/thm7
cp -R "$bundle"/inputs/* results/thm7/
g++ -O2 -std=c++17 -fPIC -shared "$bundle/src/cert_round.cpp" -Wl,-l:libmpfr.so.6 -o build/cert_round.so
g++ -O3 -frounding-math -ffp-contract=off -std=c++17 -fPIC -shared "$bundle/src/tight_directed.cpp" -o build/tight_directed.so
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCH_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
"${PY:-python3}" "$bundle/src/t7_verify.py" "$bundle" "$output"
