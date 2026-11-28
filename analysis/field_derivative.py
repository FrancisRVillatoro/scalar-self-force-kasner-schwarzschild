r"""
C2: u.f from the regular field by local differentiation near the singularity, independent of the global fit.

For r <= 0.05M (and up to r = 0.072M for display), y = tau_s Phi^R/(Cq) of the full history (F60 for l <= 60,
D1 above) is fitted, around each radius, with polynomials of degree 2 and 3 in x = ln(tau_s/M) over 5 and 7
neighbouring radii (centred where possible), weighted with the default errors;
q dPhi^R/dtau = C q^2 (y - dy/dx)/tau_s^2.  Value: degree 3, 7 radii.  Error: half-range over the four local
fits (+) half-range over the data realizations of C1 (meshes of F60 and D1, splice at l = 40, 50, 60,
cut 6, 8, 10 r/tau_s, last mode 640 or 400).  The mode sum of u.f is computed for the same realizations,
so the paired difference (modes - field) is also given.
Usage: python3 field_derivative.py  ->  field_derivative.json (stdout: log)
"""
import itertools
import json
import os
import numpy as np
from resum_lib import Plunge, FullHistory, plunge_defaults, C_K

R_MAX = 0.0725
VARIANTS = [(2, 5), (3, 5), (2, 7), (3, 7)]
CENTRAL = (3, 7)


def local_deriv(x, y, w, k, deg, npt):
    n = x.size; h = npt // 2
    lo, hi = k - h, k + h + 1
    if lo < 0:
        lo, hi = 0, npt
    if hi > n:
        lo, hi = n - npt, n
    X = x[lo:hi] - x[k]
    A = np.vander(X, deg + 1)
    W = w[lo:hi]
    c, *_ = np.linalg.lstsq(A * W[:, None], y[lo:hi] * W, rcond=None)
    return c[-1] - c[-2]          # y - dy/dx at x_k


if __name__ == "__main__":
    pl = Plunge()
    fh = FullHistory(pl)
    dval, derr, dsrc, res = plunge_defaults()
    r, ts = pl.r, pl.ts
    x = np.log(ts)
    # weights: default (full-history) errors of the field
    eh = derr[0]
    euh = derr[1]
    w = 1.0 / (ts * eh / abs(C_K))
    idx = np.where(r <= R_MAX)[0]
    reals = list(itertools.product(("best", "fine"), ("best", "fine"), (40, 50, 60), (6.0, 8.0, 10.0), (640, 400)))
    D = np.full((len(reals), len(VARIANTS), r.size), np.nan)      # field derivative, tau^2 u.f / C
    U = np.full((len(reals), r.size), np.nan)                       # mode sum, tau^2 u.f / C
    for i, (Fm, Dm, Ls, c, Lmax) in enumerate(reals):
        v, _, _ = fh.sums(c=c, Lmax=Lmax, Fm=Fm, Dm=Dm, Ls=Ls)
        y = ts * v[0] / C_K
        U[i] = ts**2 * v[1] / C_K
        ok = np.isfinite(y)
        for j, (deg, npt) in enumerate(VARIANTS):
            for k in idx:
                if not ok[k]:
                    continue
                kk = np.where(ok)[0]
                D[i, j, k] = local_deriv(x[kk], y[kk], w[kk], int(np.where(kk == k)[0][0]), deg, npt)
    i0 = reals.index(("best", "best", 60, 8.0, 640)); jc = VARIANTS.index(CENTRAL)
    val = D[i0, jc]
    e_var = 0.5 * (np.nanmax(D[i0], axis=0) - np.nanmin(D[i0], axis=0))
    e_real = 0.5 * (np.nanmax(D[:, jc], axis=0) - np.nanmin(D[:, jc], axis=0))
    err = np.hypot(e_var, e_real)
    um = ts**2 * dval[1] / C_K; eum = ts**2 * derr[1] / abs(C_K)          # default mode sum (selected source)
    umh = U[i0]; eumh = ts**2 * euh / abs(C_K)                            # full-history mode sum
    dev = (umh - val) / np.hypot(eumh, err)
    pair = U[:, None, :] - D                                              # paired differences, all variants
    pair_max = np.nanmax(np.abs(pair), axis=(0, 1))
    old = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plunge", "derived_F2.json")))
    out = dict(r=r[idx].tolist(), tau=ts[idx].tolist(), field=val[idx].tolist(), field_err=err[idx].tolist(),
               err_variants=e_var[idx].tolist(), err_realizations=e_real[idx].tolist(),
               modes_fh=umh[idx].tolist(), modes_fh_err=eumh[idx].tolist(),
               modes_default=um[idx].tolist(), modes_default_err=eum[idx].tolist(), src_uf=list(dsrc[1][idx]),
               dev_sigma=dev[idx].tolist(), paired_maxabs=pair_max[idx].tolist(),
               old_field=np.array(old["uf_field_tau2_over_C"])[idx].tolist(),
               old_field_err=np.array(old["uf_field_err_tau2_over_C"])[idx].tolist(),
               variants=VARIANTS, central=CENTRAL, n_realizations=len(reals))
    json.dump(out, open("field_derivative.json", "w"), indent=1)
    print(f"{'r/M':>8} {'tau_s':>9} | {'field (local)':>18} {'var':>6} {'real':>6} | {'old field':>16} | "
          f"{'modes (full)':>16} {'dev':>6} | {'modes (default)':>16} src | max|paired|")
    for k in idx:
        print(f"{r[k]:8.5f} {ts[k]:9.3e} | {val[k]:9.4f} +- {err[k]:.4f} {e_var[k]:6.4f} {e_real[k]:6.4f} | "
              f"{old['uf_field_tau2_over_C'][k]:7.4f} +- {old['uf_field_err_tau2_over_C'][k]:.4f} | "
              f"{umh[k]:7.4f} +- {eumh[k]:.4f} {dev[k]:+6.2f} | {um[k]:7.4f} +- {eum[k]:.4f} {dsrc[1][k][:4]} | {pair_max[k]:.4f}")
    m = r[idx] <= 0.05
    print(f"r <= 0.05M: max |modes(full) - field| = {np.nanmax(np.abs(dev[idx][m])):.2f} combined sigma;"
          f" median error of the field derivative {np.nanmedian(err[idx][m]):.4f}"
          f" (variants {np.nanmedian(e_var[idx][m]):.4f}, realizations {np.nanmedian(e_real[idx][m]):.4f})")
