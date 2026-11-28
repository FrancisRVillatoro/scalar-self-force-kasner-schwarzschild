#!/usr/bin/env bash
# Comparison with Fig. 9 of Wardell et al., Phys. Rev. D 89, 084021 (2014), at r = 6M (Appendix E).
# Input: rad.pdf, the file of that figure in the source of arXiv:1401.1506v1 (https://arxiv.org/abs/1401.1506v1,
# "TeX Source"), copied into this folder.  Needs ../plunge/exterior_F2.json and ../plunge/exterior_field.json,
# and PyMuPDF.  Seconds.
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -f rad.pdf ]; then
    echo "wardell_comparison/rad.pdf is missing: take it from the source of arXiv:1401.1506v1"
    exit 1
fi

python3 extract_rad.py rad.pdf rad_curves.npz                      # curves and error bands in data units
python3 compare_wardell.py | tee compare_wardell.log               # wardell_compare.json
