#!/usr/bin/env bash
# Value of C for the Schwarzschild exponents, Eq. (31): joint refinement in the infrared cut and in the
# angular rule (Table XV) and one-at-a-time variants (Table XIV), with the C/OpenMP kernels (gcc with OpenMP).
# About 10 min on 2 cores.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out build

python3 test_d3.py | tee test_d3.log                               # C kernels against the Numba solver
OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} python3 -u d3_run.py --out out --build build | tee d3_run.log
python3 -u d3_kconv.py | tee d3_kconv.log
