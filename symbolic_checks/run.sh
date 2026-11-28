#!/usr/bin/env bash
# Symbolic checks of the singular field to first order in the distance (Appendix B), with SymPy.  Seconds.
set -euo pipefail
cd "$(dirname "$0")"

python3 singular_field_degree_one.py | tee singular_field_degree_one.log
python3 ppv_gradient_check.py | tee ppv_gradient_check.log
