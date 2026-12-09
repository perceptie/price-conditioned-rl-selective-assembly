#!/usr/bin/env bash
set -euo pipefail
bundle=$(cd "$(dirname "$0")" && pwd)
(cd "$bundle" && sha256sum --quiet -c SHA256SUMS)
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
for pass in first second; do
  g++ -O2 -std=c++17 -I"$bundle/include" "$bundle/cert_thm6_mpfr.cpp" -Wl,-l:libmpfr.so.6 -Wl,-l:libgmp.so.10 -o "$scratch/$pass"
  "$scratch/$pass" > "$scratch/$pass.json"
  cmp "$scratch/$pass.json" "$bundle/expected.json"
done
cmp "$scratch/first.json" "$scratch/second.json"
"${PY:-python3}" "$bundle/check_endpoints.py" "$scratch/first.json"
sha256sum "$scratch/first.json" "$scratch/second.json" | cut -d ' ' -f 1
