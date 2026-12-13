"""Recompute Table S1, lower panel. Run with NumPy and SciPy on a CPU."""
from pathlib import Path
import csv
import math
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PROBES = SRC / "benchmarks"


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def compare(path):
    wanted, computed = read(ROOT/"data/benchmarks/continuous_mc.csv"), read(path)
    if len(wanted) != 4:
        raise ValueError("Check the reference data")
    maximum = 0.
    for expected, received in zip(wanted, computed, strict=True):
        for key in expected:
            if key in {"mean", "se"}:
                x, y = float(expected[key]), float(received[key])
                if not math.isclose(x, y, rel_tol=0., abs_tol=1.e-12):
                    raise ValueError((key, x, y))
                maximum = max(maximum, abs(x-y))
            elif expected[key] != received[key]:
                raise ValueError((key, expected[key], received[key]))
    print(f"Table S1, lower panel: 4 x 120,000 draws. Maximum absolute error {maximum:.3g}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    env = dict(os.environ, PYTHONPATH=str(SRC), OPENBLAS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1", EXPORT_POLICY="1",
               FORCE_CELL="1")
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work/"tmp").mkdir()
        for command in ([PROBES/"reversal.py", "321", "24", "1", "0"],
                        [PROBES/"continuous_mc.py"]):
            subprocess.run([sys.executable, "-B", *command], env=env, check=True, cwd=work)
        compare(work/"continuous_mc.csv")
