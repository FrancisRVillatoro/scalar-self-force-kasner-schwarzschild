#!/usr/bin/env bash
# Runs H1, H2 and H3 of Table VI: charges with E = 1 created inside the horizon, evolved on Kruskal null
# coordinates down to r = 0.002M with three grids each.  About 20 min on 2 cores; the raw files take about 450 MB.
set -euo pipefail
cd "$(dirname "$0")"

# arguments: r_on  r_min  l_max  N-list  proper duration of the switch-on
python3 -u run_schw.py 1.0 0.002 500 3000,4500,6000 0.4 | tee H1.log     # H1
python3 -u run_schw.py 0.5 0.002 400 3000,4500,6000 0.15 | tee H2.log    # H2
python3 -u run_schw.py 1.0 0.002 500 3000,4500,6000 0.1 | tee H3.log     # H3
python3 final_analysis.py "schw_r01_rmin0.002_N{N}_L500_sw0.4.npz" 3000,4500,6000 > schw_r01_rmin0.002_NALL_L500_sw0.4_final.txt
python3 final_analysis.py "schw_r00.5_rmin0.002_N{N}_L400_sw0.15.npz" 3000,4500,6000 > schw_r00.5_rmin0.002_NALL_L400_sw0.15_final.txt
python3 final_analysis.py "schw_r01_rmin0.002_N{N}_L500_sw0.1.npz" 3000,4500,6000 > schw_r01_rmin0.002_NALL_L500_sw0.1_final.txt
