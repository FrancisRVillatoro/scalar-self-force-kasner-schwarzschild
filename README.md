# scalar-self-force-kasner-schwarzschild

Code of the article

> F. R. Villatoro, *Self-force on a scalar charge near Kasner singularities and inside a Schwarzschild black hole*
> (submitted to Physical Review D).

The code computes the regular field and the self-force on a point scalar charge in two settings. In exact Kasner
metrics it evaluates, by Fourier-mode quadratures, the coefficients $C$ (regular field of a comoving charge), $G$
(first order in a residual velocity) and $\kappa=-(C+G)$ over the Kasner exponents, with exact modes for the
exponents of the Schwarzschild interior and a switch-on test of the adiabatic definition. For a charge falling
radially into a Schwarzschild black hole it evolves the multipoles of the field in the time domain on null grids
regular at the horizon, regularizes the mode sums down to $r=10^{-3}M$, and compares the limits with the Kasner
coefficients.

The repository contains code only, plus two small input files with values read off figures of Barack and Burko,
Phys. Rev. D **62**, 084040 (2000). Every data file, table entry and figure of the article is produced by the
scripts, which write their results into their own folder.

## Requirements

- Python 3.11 or later with NumPy, SciPy, Numba, mpmath, SymPy and Matplotlib (`requirements.txt`); PyMuPDF only
  for the comparison with Wardell et al.
- A C compiler with OpenMP (gcc) for the kernels of `kasner_convergence/`, `kasner_exact_modes/` and
  `plunge_f640/`.
- A Slurm cluster for run F640 (`plunge_f640/`); everything else runs on a workstation.

Versions used for the article: Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Numba 0.68.1, mpmath 1.3.0,
SymPy 1.14.0, Matplotlib 3.11.2, PyMuPDF 2.2 and gcc 13.3.0; run F640 used Python 3.11.4, NumPy 1.24.3 and
gcc 15.3.0 on the cluster. `kasner_C/fastmodes.py`, `kasner_C/kasner3.py` and `kasner_switch_on/d2_core.py`
take the coefficients of the DOP853 method from a private module of SciPy
(`scipy.integrate._ivp.dop853_coefficients`).

## Layout

| Folder | Contents | Article |
|---|---|---|
| `kasner_C/` | Kasner modes (adiabatic series, DOP853 in Numba), quadratures for $C$ with two equal exponents and with three distinct exponents, validation, family $p_2=p_3$, vacuum circle, points off the circle and inside the disk | Secs. III and IV, Tables I to V and XVII |
| `kasner_convergence/` | C/OpenMP version of the mode solver; joint refinement of $C$ for the Schwarzschild exponents and one-at-a-time variants | Eq. (31), Tables XIV and XV |
| `kasner_G/` | modes for an exponential source and adiabatic remainders; $G$, $\kappa$, Milne control, comparison with the plunge | Sec. III C, Eq. (32), Table XIV |
| `kasner_switch_on/` | switch-on test of the adiabatic definition of $C$ and $G$ | Sec. III E, Fig. 1, Table XVI |
| `kasner_exact_modes/` | exact modes off the axes for the Schwarzschild exponents (biconfluent Heun functions and power series, mpmath) and comparison with the production modes | Appendix A, Sec. III E |
| `symbolic_checks/` | singular field to first order in the distance | Appendix B |
| `histories/` | runs H1 to H3: charges with $E=1$ created inside the horizon | Secs. V and VI |
| `plunge/` | radial plunge from rest at $r^*_0=40M$: runs X, F25, F60 and S1 to S4, extraction, regularization of the field and of the force, exterior comparison with Barack and Burko | Secs. V and VI, Appendices C to F |
| `plunge_f640/` | run F640 (multipoles $41\le\ell\le640$ of the full history) on a Slurm cluster, with C/OpenMP kernels | Table VI |
| `analysis/` | Kasner limit of the sums, realizations of the data, closures, error budgets, checks of F640 and of the late starts | Sec. VI, Appendices E and F |
| `wardell_comparison/` | comparison with Fig. 9 of Wardell et al., Phys. Rev. D **89**, 084021 (2014), at $r=6M$ | Appendix E |
| `figures/` | the 30 panels of the 18 figures, one PDF per panel | Figs. 1 to 18 |

Geometrized units with $q=1$; in Kasner, $T=1$ at the field point; in Schwarzschild, $M=1$.

## Running

`run_all.sh` runs everything in order. Each folder also has a `run.sh` with its own steps, which can be run
separately once the folders it reads from have been run.

```bash
bash run_all.sh          # about 7 h on 2 cores and 3 GB of disk, without run F640
bash run_all.sh final    # after run F640: final stage of the plunge, analyses, comparisons, figures
```

The order is `kasner_C`, `kasner_convergence`, `kasner_G`, `kasner_switch_on`, `kasner_exact_modes`,
`symbolic_checks`, `histories` and `plunge` (first stage); then, with run F640, the final stage of `plunge`,
`kasner_G/compare_schw.py`, `analysis`, `wardell_comparison` and `figures`. The longest parts on 2 cores are
`kasner_C` (about 3 h) and the first stage of `plunge` (about 2.5 h).

### Run F640 on a cluster

Run F640 evolves the multipoles $41\le\ell\le640$ in five blocks, each with two steps (`plunge_f640/d1_tasks.txt`).
For the article its largest task, $481\le\ell\le640$ with the finer step, ran for 71 min on 32 cores with a peak of
11 GB of memory.

1. Copy the repository to the cluster and, from its root, put the code of the run into `$BASE/code`, with the
   value of `BASE` set in `plunge_f640/submit_d1.sh`, `d1_task.slurm` and `d1_merge.slurm` (change it there if
   needed):
   `BASE=$FSCRATCH/self_force_f640 && mkdir -p $BASE/code $BASE/logs && cp plunge_f640/* plunge/plunge.py plunge/modes.py $BASE/code/`
2. Submit: `bash $BASE/code/submit_d1.sh`. A merge job starts when the ten tasks have ended and writes
   `$BASE/down/d1_results.tar.gz`.
3. Extract `d1_results/d1_modes.npz` from that archive into `plunge/` and run `bash run_all.sh final`.

The resources in `d1_tasks.txt` and the line `module load python/3.11.4` of the Slurm scripts are those of the
cluster used for the article (Picasso, SCBI, Universidad de Málaga).

## Correspondence with the article

### Figures

The panels are written by `figures/make_article_figures.py`; the table gives the data that each one reads.

| Figure | Panels | Data |
|---|---|---|
| 1 | `kasner_switch_on_relative`, `kasner_switch_on_cumulative` | `kasner_switch_on/d2_summary.json`, `raw_kasD4b20.npz`, `raw_milD4b20.npz` |
| 2 | `kasner_C_cumulative` | `kasner_C/family_scan.json` |
| 3 | `kasner_G_cumulative_milne`, `kasner_G_cumulative_kasner` | `kasner_G/drag_baseline.json`, `drag_baseline.npz` |
| 4 | `kasner_C_family`, `kasner_C_family_zero` | `kasner_C/family_results.json` |
| 5 | `kasner_C_arc`, `kasner_C_vs_K` | `kasner_C/arc_results.json` |
| 6 | `kasner_C_zero_curve` | `kasner_C/arc_results.json` |
| 7 | `kasner_C_local_tail` | `kasner_C/family_results.json` |
| 8 | `schw_F2_exterior_u`, `schw_F2_exterior_e` | `plunge/f2_check.json` |
| 9 | `schw_F2_interior_u`, `schw_F2_interior_e` | `analysis/plateaus_interior.json` |
| 10 | `schw_transients` | `analysis/overlap_checks.json` |
| 11 | `schw_PhiR_plunge` | `plunge/interior_results.json`, `plunge/exterior_field.json` |
| 12 | `schw_PhiR_kasner`, `schw_PhiR_approach` | `plunge/interior_results.json`, `plunge/derived.json`, `analysis/history_runs_psum.json`, `analysis/history_fits.json` |
| 13 | `schw_uf_interior`, `schw_force_errors` | `plunge/derived_F2.json`, `analysis/field_derivative.json` |
| 14 | `schw_ef_loglog`, `schw_ef_scaled` | `plunge/derived_F2.json`, `kasner_G/compare_schw.json` |
| 15 | `schw_kappa` | `plunge/derived_F2.json`, `kasner_G/compare_schw.json` |
| 16 | `schw_zeta_realizations`, `schw_force_realizations` | `analysis/realizations_all.json`, `analysis/sum_closures.json` |
| 17 | `schw_ext_frstar`, `schw_ext_ft` | `plunge/exterior_F2.json`, `plunge/bb_digitized.py` |
| 18 | `schw_ext_partial_frstar`, `schw_ext_partial_ft` | `plunge/exterior_F2.json` |

### Tables

| Table | Script | Output |
|---|---|---|
| I | `kasner_C/family_analysis.py` | `family_results.json`, `family_analysis.txt` |
| II to V | `kasner_C/arc_analysis.py` (Table V also uses `family_results.json`) | `arc_results.json`, `arc_analysis.txt` |
| VI | runs: `plunge/run.sh`, `plunge_f640/d1_tasks.txt`, `histories/run.sh` | |
| VII | `plunge/f2_check.py` | `f2_check.json` |
| VIII | `plunge/interior_analysis.py`, `plunge/derived_F2.py`, `analysis/field_derivative.py` | `interior_results.json`, `derived_F2.json`, `field_derivative.json` |
| IX | `analysis/history_fits.py` | `history_fits.json` |
| X | `analysis/realizations.py`, `analysis/sum_closures.py` | `realizations.json`, `sum_closures.json` |
| XI, XII | `plunge/exterior_F2.py` (values of Barack and Burko in `bb_digitized.py`) | `exterior_F2.json` |
| XIII | `analysis/exterior_closure17.py` | `exterior_closure17.json` |
| XIV | `kasner_convergence/d3_kconv.py` ($C$), `kasner_G/drag_convergence.py` ($G$) | `out/d3_kconv.json`, `drag_convergence.json` |
| XV | `kasner_convergence/d3_run.py` | `out/d3_C.json`, `out/d3_summary.txt` |
| XVI | `kasner_switch_on/d2_summary.py` | `d2_summary.json` |
| XVII | `kasner_C/validate3.py` (resolutions Ra, Rb, Rc in `arc_scan.py`) | `validate3.json` |
| XVIII | `plunge/convergence.py` | `convergence.json` |
| XIX, XX | `analysis/force_budget.py` | `force_budget.json` |
| XXI | `analysis/realizations.py` | `realizations.json` |

### Other results quoted in the text

- Validation of the Kasner modes (Sec. III E): `kasner_C/validate_modes.py` (Lommel solutions on the axes),
  `kasner_G/test_solver.py` (Lommel solutions for the sources used for $G$, adiabatic remainders), `kasner_C/isotropic_check.py`
  and `kasner_C/axis_check.py` (closed forms), `kasner_C/kasner_convergence.py` (Milne control of $C$),
  `kasner_exact_modes/` (72 points off the axes), `kasner_convergence/test_d3.py`, `kasner_switch_on/test_d2.py`.
- Symbolic derivation of the source of the remainder equation: `kasner_G/derive_source.py`.
- Comparison of individual modes with Barack and Burko (Appendix E): `plunge/bb_modes_compare.py`.
- Comparison with Wardell et al. (Appendix E): `wardell_comparison/`.

## Inputs that are not computed

- `plunge/bb_digitized.py` and `plunge/bb_fig3b.json`: values read off Figs. 4B and 3B of Barack and Burko,
  Phys. Rev. D **62**, 084040 (2000).
- `wardell_comparison/rad.pdf` is not included: it is the file of Fig. 9 of Wardell et al., Phys. Rev. D **89**,
  084021 (2014), in the source of arXiv:1401.1506v1 (link "TeX Source" of https://arxiv.org/abs/1401.1506v1).
  Copy it into `wardell_comparison/` before running that folder.

## Notes

- Initial data of the Kasner modes. `kasner_C/fastmodes.py` and `kasner_C/kasner3.py` cut the adiabatic series at
  its smallest term (`trunc="optimal"`, the default), as for the values of $C$ along the family, on the vacuum
  circle and in Table XVII; `trunc="all"` sums all the terms, as `kasner_convergence/d3_lib.py` does for the value
  of Eq. (31). The environment variable `KASNER_TRUNC=all` changes the default, which gives the comparison of the
  two rules in Appendix F.
- $\kappa$ in `kasner_G/drag_baseline.py` uses the value of $C$ of Eq. (31).
- Run F640 is called D1 in the file names of `plunge_f640/` and in `plunge/interior_analysis.py`
  (`D1_MODES=d1_modes.npz`), and the late starts S1 to S4 are called E, G, C and D in `plunge/`. Runs H1, H2 and
  H3 are called A, B and C in `analysis/history_runs_psum.py`.

## License

MIT (`LICENSE`).

## Citation

Please cite the article and this repository (`CITATION.cff`).
