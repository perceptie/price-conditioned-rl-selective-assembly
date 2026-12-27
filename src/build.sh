#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
CCX=${CXX:-g++}
stage=$(mktemp -d "$TMPDIR/native.XXXXXXXX")
strict=(-frounding-math -ffp-contract=off)
shared=(-O3 -std=c++17 -fPIC -shared)
"$CCX" "${shared[@]}" -x c++ src/ledger_v2.cu -o "$stage/ledger_v2.so"
"$CCX" "${shared[@]}" -x c++ src/ledger_kernel.cu -o "$stage"/ledger_features.so
"$CCX" "${shared[@]}" -fopenmp src/bellman_kernel.cpp -o "$stage"/bellman_kernel.so
for unit in replacement_tree sp_tree_v2 hetero_tree; do
    "$CCX" "${shared[@]}" "src/$unit.cpp" -o "$stage/$unit.so"
done
"$CCX" -std=c++17 -O2 "${strict[@]}" -Isrc/include src/cert_thm6_mpfr.cpp -Wl,-l:libmpfr.so.6 -Wl,-l:libgmp.so.10 -o "$stage"/cert_thm6
"$CCX" "${shared[@]}" "${strict[@]}" src/cert_round.cpp -Wl,-l:libmpfr.so.6 -o "$stage"/cert_round.so
"$CCX" "${shared[@]}" "${strict[@]}" src/tight_directed.cpp -o "$stage"/tight_directed.so

mv "$stage/ledger_v2.so" src/
mv "$stage"/* build/
rmdir "$stage"
