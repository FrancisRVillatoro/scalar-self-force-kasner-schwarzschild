#!/usr/bin/env bash
# Switch-on test of the adiabatic definition of C and G (Sec. III E, Fig. 1, Table XVI).  Uses ../kasner_G.
# About 10 min on 2 cores; the raw files take about 240 MB.
set -euo pipefail
cd "$(dirname "$0")"

python3 test_d2.py | tee test_d2.log                               # checks against independent integrations
python3 -u d2_run.py kas kasD4b20 4 20 1 | tee kasD4b20.log           # Schwarzschild exponents, Delta s_on = 4
python3 -u d2_run.py kas kasD2b20 2 20 1 | tee kasD2b20.log           # Delta s_on = 2
python3 -u d2_run.py kasbase kasD4b20_f1 4 20 1 | tee kasD4b20_f1.log # refinement test on the base domain
python3 -u d2_run.py kasbase kasD4b20_f2 4 20 2 | tee kasD4b20_f2.log # the same with halved panel widths
python3 -u d2_run.py mil milD4b20 4 20 1 | tee milD4b20.log           # Milne control
python3 d2_milne.py | tee d2_milne.log                             # milne_summary.json
python3 d2_summary.py | tee d2_summary.log                         # d2_summary.json
