#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
out="$JIMS_ROOT/results/verification/r1"
mkdir -p "$out"
case "$1" in
  thm6)
    b="$JIMS_ROOT/inputs/thm6"; (cd "$b"; sha256sum -c --quiet SHA256SUMS)
    for pass in first second; do
      g++ -std=c++17 -O2 -frounding-math -ffp-contract=off -I"$b/include" "$b/cert_thm6_mpfr.cpp" -Wl,-l:libmpfr.so.6 -Wl,-l:libgmp.so.10 -o "$JIMS_ROOT/build/thm6_$pass"
      "$JIMS_ROOT/build/thm6_$pass" > "$out/thm6_$pass.json"; cmp "$out/thm6_$pass.json" "$b/expected.json"
    done
    cmp "$out/thm6_first.json" "$out/thm6_second.json"; "$PY" "$b/check_endpoints.py" "$out/thm6_first.json"
    "$PY" -c 'import json,sys; from decimal import Decimal as D; g=[D(x["gap_LB"]) for x in json.load(open(sys.argv[1]))["regions"]]; print(g); assert all(x>=D(y) for x,y in zip(g,["0.010331720","0.010331720","0.009402658","0.009402658"],strict=True))' "$out/thm6_first.json";;
  thm7)
    b="$JIMS_ROOT/inputs/thm7"; (cd "$b"; sha256sum -c --quiet SHA256SUMS)
    work=$(mktemp -d); cd "$work"; ln -s "$JIMS_ROOT/build" build; mkdir -p results/thm7
    cp -R "$b"/inputs/* results/thm7/
    "$PY" "$b/src/t7_verify.py" "$b" "$out/thm7.json";;
  balanced)
    cd inputs/balanced/balanced
    "$PY" source/commit_boundary_coefficient.py --cells 1000 --output "$out/coefficient"
    "$PY" source/observe_first_classification.py --input coefficient_input.json --output "$out/classification"
    "$PY" -c 'import json,sys;from pathlib import Path; p=Path(sys.argv[1]); assert json.load(open("coefficient_input.json"))["cases"]==json.load(open(p/"coefficient/report.json"))["cases"]; assert json.load(open("classification_reference.json"))["cases"]==json.load(open(p/"classification/report.json"))["cases"]' "$out"
    cd source; "$PY" -B -m unittest -v test_commit_boundary_coefficient.PrimitiveTests test_observe_first_classification;;
  *) exit 2;;
esac
