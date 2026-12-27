Theorem 7 replay, x86-64 Linux

Run bash run_verify.sh [output-log.json]. Set PY to the intended Python 3 interpreter with NumPy. This package uses g++ with C++17, MPFR 4.2.1 (libmpfr.so.6) and a temporary working directory. The original tested NumPy version is in verified_replay.json. The 64-read fine-grid case is the longest case.

The directory inputs contains the exact frozen JSON files consumed by solve(). busy16 and overload16 take best_finite from the repricing files. All other cases take rho from the original 101-bin files. Python decodes the input numbers as binary64 and Fraction captures those binary values exactly before directed action-cost rounding. The two nested endpoint objects original and p_f each contain root, steady and finite upper bounds. The runner verifies all six endpoints and all non-timing metadata for every configuration.

src/fluid_certificate.py is the frozen engine with its unused "from suite import DONOR" import removed to permit standalone execution. The unedited file is included in upstream. The C++ Bellman and folded-normal kernels are the exact frozen source files. The Bellman kernel is built with -frounding-math -ffp-contract=off. Each invocation builds the native libraries in a fresh directory and computes all nine scenarios. The expected files are used for configuration and comparison; the output directory starts empty.
