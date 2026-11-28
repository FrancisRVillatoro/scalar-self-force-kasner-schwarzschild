#!/usr/bin/env bash
# Coefficient G (first order in the residual velocity) and kappa = -(C + G) for the Schwarzschild exponents,
# with the Milne control (Sec. III C, Eq. (32), Table XIV).  About 15 min on 2 cores.
# compare_schw.py, the comparison with the plunge, needs ../plunge/derived_F2.json and is run by ../run_all.sh
# after the plunge.
set -euo pipefail
cd "$(dirname "$0")"

python3 test_solver.py | tee test_solver.log                       # Lommel solutions on the axes, remainders
python3 derive_source.py | tee derive_source.log                   # symbolic source of the remainder equation
python3 -u drag_convergence.py | tee drag_convergence.log          # one-at-a-time variants and Milne controls
python3 -u drag_baseline.py | tee drag_baseline.log                # G, the integrand of Fig. 3, kappa
