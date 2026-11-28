#!/usr/bin/env bash
# Regenerates every result, table and figure of the article, in order.
#   bash run_all.sh          Kasner computations, symbolic checks, runs H1 to H3 and the first stage of the
#                            plunge (about 7 h on 2 cores and 3 GB of disk); if plunge/d1_modes.npz is present,
#                            also the steps that need run F640
#   bash run_all.sh final    only the steps that need run F640: final stage of the plunge, comparison of kappa with
#                            the plunge, analyses of the sums, comparison with Wardell et al. (if
#                            wardell_comparison/rad.pdf is present) and figures
# Run F640 is computed on a Slurm cluster with plunge_f640/ (see README.md); its output d1_modes.npz goes into
# plunge/.
set -euo pipefail
cd "$(dirname "$0")"

after_f640() {
    (cd kasner_G && python3 compare_schw.py | tee compare_schw.log)
    bash analysis/run.sh
    if [ -f wardell_comparison/rad.pdf ]; then
        bash wardell_comparison/run.sh
    else
        echo "Comparison with Wardell et al. skipped: wardell_comparison/rad.pdf is missing (see README.md)"
    fi
    bash figures/run.sh
}

if [ "${1:-}" = "final" ]; then
    bash plunge/run.sh final
    after_f640
    exit 0
fi

bash kasner_C/run.sh
bash kasner_convergence/run.sh
bash kasner_G/run.sh
bash kasner_switch_on/run.sh
bash kasner_exact_modes/run.sh
bash symbolic_checks/run.sh
bash histories/run.sh
bash plunge/run.sh
if [ ! -f plunge/d1_modes.npz ]; then
    echo "Stopped before the steps that need run F640. After computing it with plunge_f640/ and copying"
    echo "d1_modes.npz into plunge/, run: bash run_all.sh final"
    exit 0
fi
after_f640
