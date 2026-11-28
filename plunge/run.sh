#!/usr/bin/env bash
# Radial plunge of a scalar charge released from rest at r*_0 = 40M (Secs. V and VI, Appendices C to F).
#   bash run.sh          runs X, F25, F60 and S1 to S4 of Table VI and the analyses that do not need run F640
#                        (about 2.5 h on 2 cores and 2.3 GB of disk), then the final stage if d1_modes.npz exists
#   bash run.sh final    final stage only: interior field and force with the full history (F60 + F640)
# Run F640 (multipoles 41 to 640) is computed on a cluster with ../plunge_f640; its result d1_modes.npz
# (in d1_results.tar.gz) must be copied into this folder before the final stage.
# bb_digitized.py and bb_fig3b.json are inputs: values read off Figs. 4B and 3B of Barack and Burko (2000).
set -euo pipefail
cd "$(dirname "$0")"

first_stage() {
    # run X (exterior, l <= 25, four steps) and the comparison with Barack and Burko
    python3 -u run_ext_set.py 0.025,0.0125,0.00625,0.003125 | tee ext_runs.log
    python3 -u exterior_analysis.py ext_h0.025_L25.npz ext_h0.0125_L25.npz ext_h0.00625_L25.npz | tee exterior_analysis.log
    python3 -u bb_modes_compare.py | tee bb_modes_compare.log
    # runs F25 (l <= 25, three steps) and F60 (l <= 60, two steps), through the horizon to r = 0.001M
    python3 -u run_full_set.py 25 0.001 0.025,0.0125,0.00625 | tee full_runs.log
    python3 -u run_full_set.py 60 0.001 0.0125,0.00625 | tee -a full_runs.log
    # late starts S1 (r_on = 1.99M, 1.0M), S2 (1.99M, 0.8M), S3 (1.9M, 0.6M), S4 (1.5M, 0.4M), l <= 400
    python3 -u run_interior_set.py 1.99 1.0 400 0.001 6750,9000 | tee late_runs.log
    python3 -u run_interior_set.py 1.99 0.8 400 0.001 6750,9000 | tee -a late_runs.log
    python3 -u run_interior_set.py 1.9 0.6 400 0.001 5000,6750,9000 | tee -a late_runs.log
    python3 -u run_interior_set.py 1.5 0.4 400 0.001 6400,8500 | tee -a late_runs.log
    # analyses that do not need run F640
    python3 -u convergence.py | tee convergence.log                 # Table XVIII
    python3 -u interior_analysis.py | tee interior_analysis_F60.log  # writes modes_at_eval_L1_60.npz
    python3 -u plateaus.py | tee plateaus.log
    python3 -u history_check.py | tee history_check.log
    python3 -u exterior_field.py | tee exterior_field.log
    python3 -u f2_check.py | tee f2_check.log           # Fig. 8, Table VII
    python3 -u exterior_F2.py | tee exterior_F2.log     # Figs. 17 and 18, Tables XI and XII
}

final_stage() {
    if [ ! -f d1_modes.npz ]; then
        echo "plunge/d1_modes.npz is missing: run F640 with ../plunge_f640 and copy d1_results/d1_modes.npz here"
        exit 1
    fi
    # full history: F60 for l <= 60 and F640 above (Table VIII, Figs. 11 to 15)
    FROM_MODES=modes_at_eval_L1_60.npz D1_MODES=d1_modes.npz python3 -u interior_analysis.py | tee interior_analysis.log
    FORCE_METHOD=fit FROM_MODES=modes_at_eval_L1_60.npz D1_MODES=d1_modes.npz OUT=interior_results_fitP.json \
        python3 -u interior_analysis.py | tee interior_analysis_fitP.log
    python3 -u derived.py | tee derived.log
    python3 -u derived_F2.py | tee derived_F2.log
}

if [ "${1:-}" != "final" ]; then
    first_stage
    if [ ! -f d1_modes.npz ]; then
        echo "First stage done. Run F640 with ../plunge_f640, copy d1_modes.npz here and run: bash run.sh final"
        exit 0
    fi
fi
final_stage
