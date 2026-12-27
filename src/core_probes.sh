#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
base="${PROBE_SOURCE_DIR:-$JIMS_ROOT/inputs/probes}"
if [[ "${1:-}" == prepare && ! -d "$base/round2_b" ]]; then
    echo "The historical driver needs external round2_b and probe_b sources under PROBE_SOURCE_DIR. For Table S1, use scripts/replay_continuation.py." >&2
    exit 2
fi
w="$JIMS_ROOT/results/verification/probes"; mkdir -p "$w"/{tmp,ref,build}
cd "$w"
case "$1" in
prepare)
    cp "$base/round2_b"/{reversal,continuous_mc,budget,j_tail,j_extended,sequence,decouple,drift_test,control,build,stable_j}.py .
    cp "$base/round2_b"/sequence.cpp .; cp "$base/round2_b/ref"/{sp_grid.cpp,transition.cpp,a1.py} ref/
    cp "$base/probe_b"/{hetgrid,adaptive,orders,extra_checks,geometry,refine_geometry,drift}.py .
    cp "$base/round2_b/ref/a1.py" .
    "$PY" build.py; "$PY" stable_j.py; g++ -O3 -fPIC -std=c++17 -shared sequence.cpp -o seq.so
    ln -sf "$JIMS_ROOT/build/hetero_tree.so" hetero_tree.so
    ;;
mc) FORCE_CELL=1 EXPORT_POLICY=1 "$PY" reversal.py 321 24 1 0; "$PY" continuous_mc.py;;
refinements)
    cp "$base/probe_b/drift.py" .
    cp "$base/round2_b/proof_numbers.py" .
    "$PY" proof_numbers.py
    "$PY" -c 'from extra_checks import fine; fine()'
    "$PY" extra_checks.py b2
    "$PY" -c 'from refine_geometry import c1; c1()';;
budget) "$PY" budget.py "$2";;
tail) "$PY" j_tail.py 104;;
extended) "$PY" j_extended.py;;
sequence|decouple|orders) "$PY" "$1.py";;
adaptive) shift; "$PY" adaptive.py "$@";;
drift) "$PY" drift_test.py "$2";;
*) exit 2;;
esac
