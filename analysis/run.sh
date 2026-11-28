#!/usr/bin/env bash
# Analyses of the mode sums near the singularity: Kasner limit of the field and of the force for the plunge
# and runs H1 to H3, realizations of the data and fit windows, closures of the sums, error budgets, checks of
# run F640 and of the late starts, plateaus inside the horizon, closure of the exterior sums (Sec. VI and
# Appendices E and F: Tables VIII to X, XIII and XIX to XXI, Figs. 9, 10, 12, 13 and 16).
# Needs the outputs of ../plunge (both stages) and ../histories.  A few minutes.
set -euo pipefail
cd "$(dirname "$0")"

python3 history_runs_psum.py | tee history_runs_psum.log           # runs H1 to H3 with the summation rule
python3 history_fits.py | tee history_fits.log                     # Table IX
python3 realizations.py | tee realizations.log                     # Table X, Fig. 16, Table XXI
python3 field_derivative.py | tee field_derivative.log             # u.f from the field, r <= 0.05M (Table VIII, Fig. 13)
python3 force_budget.py | tee force_budget.log                     # Tables XIX and XX
python3 sum_closures.py | tee sum_closures.log                     # closures of the sums (Table X, Fig. 16)
python3 overlap_checks.py | tee overlap_checks.log                 # F640 against F60 and the late starts, Fig. 10
python3 plateaus_interior.py | tee plateaus_interior.log           # Fig. 9
python3 exterior_closure17.py | tee exterior_closure17.log         # Table XIII
