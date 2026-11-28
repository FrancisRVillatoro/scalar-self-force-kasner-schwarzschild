#!/usr/bin/env bash
# Coefficient C in Kasner metrics: validation of the mode solver, Milne control, family p2 = p3 and vacuum
# circle with points off it (Secs. III and IV of the article).  About 3 h on 2 cores.
set -euo pipefail
cd "$(dirname "$0")"

# validation and controls
python3 validate_modes.py | tee validate_modes.txt                 # exact Lommel solutions on the axes
python3 kasner_convergence.py | tee kasner_convergence.txt         # one-at-a-time variants and Milne control
python3 isotropic_check.py | tee isotropic_check.txt               # closed form at the isotropic point
python3 axis_check.py | tee axis_check.txt                         # closed form of the axis integrals

# family p2 = p3 (Table I; resolutions R1 and R2, infrared check with k_min = 1e-8)
P_PHYS="-1/3,0,1/3,2/3,-0.3,-0.25,-0.2,-0.15,-0.1,-0.05,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95,0.98,0.99,-0.32"
P_FORMAL="-0.34,-0.35,-0.4,-0.45,-0.5,-0.6,-0.7,-0.8,-0.9,-0.335,-0.336,-0.337"
python3 family_scan.py family_scan.json "$P_PHYS,$P_FORMAL" both | tee family_scan.log
python3 family_ir.py family_ir.json "0,1/3,0.5,0.8,-1/3" | tee family_ir.log
python3 family_analysis.py family_scan.json family_ir.json | tee family_analysis.txt

# three distinct exponents: validation (Table XVII), vacuum arc with resolutions Ra, Rb and Rc,
# infrared check, points off the circle (zero curve) and inside the disk (Tables II to V)
U_ARC="1,1.05,1.1,1.2,1.3,1.5,1.75,2,2.5,3,4,6,10,20"
python3 -u validate3.py validate3.json \
  "schw:d:1:6:12:0.5,schw:d:2:6:12:0.5,iso:d:1:6:12:0.5,p05:1:1:6:12:0.5,p08:1:1:6:12:0.5,schw:d:1:4:8:0.5" | tee validate3.log
python3 -u arc_scan.py arc_scan.json "$U_ARC" Ra | tee arc_scan.log
python3 -u arc_scan.py arc_scan.json "$U_ARC" Rb | tee arc_scan_Rb.log
python3 -u arc_scan.py arc_scan.json "20,10" Rc | tee arc_scan_Rc.log
python3 -u arc_scan.py arc_scan_ir.json "1,4,20" RaIR | tee arc_scan_ir.log
python3 -u arc_offcircle.py arc_offcircle.json "1.5:1.002,1.5:1.004,2.5:1.0007,2.5:1.0016,4:1.0002,4:1.0004" Ra | tee arc_offcircle.log
python3 -u arc_offcircle.py disk_check.json "1+3**0.5:0.25,1+3**0.5:0.5,1+3**0.5:0.75" Ra | tee disk_check.log
python3 arc_analysis.py | tee arc_analysis.txt                      # needs family_results.json
