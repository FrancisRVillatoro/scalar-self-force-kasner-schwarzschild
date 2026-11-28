#!/usr/bin/env bash
# Exact modes off the axes of k-space for the Schwarzschild exponents (Appendix A) and comparison with the
# production modes for C and G at 72 points (Sec. III E).  Uses ../kasner_convergence (C kernels, gcc with
# OpenMP) and ../kasner_G.  About 5 min on 2 cores.
set -euo pipefail
cd "$(dirname "$0")"

python3 -u d4_offaxis.py | tee d4_offaxis.log                      # out/d4_offaxis.json
python3 -u d4_match600.py | tee d4_match600.log                    # matching at Omega = 600 instead of 400
