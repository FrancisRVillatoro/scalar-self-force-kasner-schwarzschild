r"""
C4 (closure): how the sums are closed beyond the modes that the grids resolve, and its effect on the
extrapolated coefficients.

For each radius, quantity and data set (plunge: full history F60 + D1 up to l = 640, field, u.f, e.f; runs H1
to H3: field):
  rule     the summation rule of the paper: partial sum to L* = 8 r/tau_s, geometric continuation of the
           last block when L* exceeds the last mode
  geo-res  partial sum to L_res, the end of the last block (width r/tau_s, from 3 r/tau_s on) whose mean |y_l|
           exceeds three times the mean mesh difference (plunge: Richardson against the finest grids of F60
           and D1; H runs: Richardson N2-N3 against N3), closed with the geometric continuation of that block
  alg-res  the same, closed with a remainder proportional to 1/D4(l), D4 = (2l-3)(2l-1)(2l+3)(2l+5), matched
           to the last resolved block; since the rescaled remainders D4 y_l decrease within the computed range,
           this bounds an algebraic remainder from above
  drift    where 10 r/tau_s <= last mode, the change of the partial sums between 6 and 10 r/tau_s divided by the
           change that the remainder of alg-res would produce
  alg-6-10 partial sums at L1 = 6 and L2 = min(10 r/tau_s, last mode) extrapolated with a remainder
           proportional to 1/D4(l): S = S(L2) + [S(L2) - S(L1)] T(L2)/[T(L1) - T(L2)], T(L) = sum_{l>L} 1/D4
           (where L2 - L1 < r/tau_s the rule value is kept)
Fits with the default weights of the plunge and of the H runs: zeta_0 (models A and D, each data set
and joint), xi_0 (A), kappa_0 and eps_0 (linear in tau^{2/3}), in the default windows.
Usage: python3 sum_closures.py  ->  sum_closures.json (stdout: log)
"""
import json
import numpy as np
from resum_lib import Plunge, FullHistory, HRun, plunge_defaults, psum_single, wls, SUB, joint_intercept, C_K, KAPPA_K, EPS_K, LD
from force_budget import D4, tail4

CLOS = ("rule", "geo-res", "alg-res", "alg-6-10")


def closures(y, g, rt, Lmax):
    S = np.cumsum(y[:Lmax + 1])
    w = max(1, int(round(rt)))
    out = dict.fromkeys(CLOS, np.nan)
    out["rule"] = psum_single(y, rt, Lmax, 8.0)[0]
    Lres, L0 = None, int(round(3 * rt))
    while L0 + w <= Lmax:
        blk = slice(L0 + 1, L0 + w + 1)
        if np.mean(np.abs(y[blk])) >= 3 * np.mean(np.abs(y[blk] - g[blk])):
            Lres, L0 = L0 + w, L0 + w
        else:
            break
    out["Lres"] = np.nan if Lres is None else Lres / rt
    out["drift_ratio"] = np.nan
    L1, L2 = int(round(6 * rt)), min(int(round(10 * rt)), Lmax)
    if Lres is not None and Lres - 2 * w >= 0:
        d1, d0 = S[Lres] - S[Lres - w], S[Lres - w] - S[Lres - 2 * w]
        rho = d1 / d0 if d0 != 0 else 0.0
        amp = d1 / np.sum(1.0 / D4(np.arange(Lres - w + 1, Lres + 1)))   # amplitude of the matched 1/D4 remainder
        out["geo-res"] = S[Lres] + (d1 * rho / (1 - rho) if 0 < rho < 0.9 else 0.0)
        out["alg-res"] = S[Lres] + amp * tail4(Lres)
        if int(round(10 * rt)) <= Lmax:
            # change of the partial sums between 6 and 10 r/tau_s, computed and predicted by the matched remainder
            out["drift_ratio"] = (S[L2] - S[L1]) / (amp * (tail4(L1) - tail4(L2)))
    if L2 - L1 >= rt:
        T1, T2 = tail4(L1), tail4(L2)
        out["alg-6-10"] = S[L2] + (S[L2] - S[L1]) * T2 / (T1 - T2)
    else:
        out["alg-6-10"] = out["rule"]
    return out


def fit0(t, y, e, sub):
    A = np.array([np.ones_like(t)] + sub(t)).T
    return wls(A, y, e)[0][0]


if __name__ == "__main__":
    pl = Plunge()
    fh = FullHistory(pl)
    dval, derr, dsrc, res = plunge_defaults()
    r, ts, rt = pl.r, pl.ts, pl.rt
    eh = derr
    yb = fh.mode_arrays(Fm="best", Dm="best", Ls=60)
    yg = fh.mode_arrays(Fm="fine", Dm="fine", Ls=60)
    P = {c: np.full((3, r.size), np.nan) for c in CLOS}
    Lres = np.full((3, r.size), np.nan)
    drift = np.full((3, r.size), np.nan)
    for k in range(r.size):
        if r[k] > 0.0725:
            continue
        for i in range(3):
            o = closures(yb[i][:, k], yg[i][:, k], rt[k], LD)
            for c in CLOS:
                P[c][i, k] = o[c] / (r[k] if i == 0 else 1.0)
            Lres[i, k] = o["Lres"]
            drift[i, k] = o["drift_ratio"]
    H = {n: HRun(n) for n in ("H1", "H2", "H3")}
    HV = {n: {c: np.zeros(h.r.size) for c in CLOS} for n, h in H.items()}
    for n, h in H.items():
        for k in range(h.r.size):
            yy = h.psi["Pb"][:, k] - 1.0 - h.d1[k] * h.B1
            gg = h.psi["fine"][:, k] - 1.0 - h.d1[k] * h.B1
            o = closures(yy, gg, h.rt[k], h.L)
            for c in CLOS:
                HV[n][c][k] = o[c] / h.r[k]
    # fits
    mz = r <= 0.0519; mf = r <= 0.05
    ey = ts * eh[0] / abs(C_K); eu = ts**2 * eh[1] / abs(C_K)
    out = dict(fits={}, shifts={}, Lres={})
    for c in CLOS:
        v = P[c].copy()
        v[:, r > 0.0725] = dval[:, r > 0.0725]      # outside the analysed range the closure is irrelevant
        f = {}
        y = ts * v[0] / C_K
        for mod in ("A", "D"):
            f[f"zeta0 plunge {mod}"] = fit0(ts[mz], y[mz], ey[mz], SUB[mod])
        sets = [(ts[mz], y[mz], ey[mz])]
        for n, h in H.items():
            mh = (h.r >= 0.0021) & (h.r <= 0.0161)
            yh = h.ts * HV[n][c] / C_K; eH = h.ts * h.err_default / abs(C_K)
            for mod in ("A", "D"):
                f[f"zeta0 {n} {mod}"] = fit0(h.ts[mh], yh[mh], eH[mh], SUB[mod])
            sets.append((h.ts[mh], yh[mh], eH[mh]))
        for mod in ("A", "D"):
            f[f"zeta0 joint {mod}"] = float(joint_intercept(sets, mod)[0])
        yu = ts**2 * v[1] / C_K
        f["xi0 A"] = fit0(ts[mf], yu[mf], eu[mf], SUB["A"])
        mk = mf & (v[2] > 0)
        kap = v[2] * ts**2 / pl.v; ek = eh[2] * ts**2 / pl.v
        f["kappa0/kappa_K"] = fit0(ts[mk], kap[mk], ek[mk], SUB["B"]) / KAPPA_K
        eps = v[2] * ts**(5 / 3); ee = eh[2] * ts**(5 / 3)
        f["eps0/eps_K"] = fit0(ts[mk], eps[mk], ee[mk], SUB["B"]) / EPS_K
        out["fits"][c] = {k: float(x) for k, x in f.items()}
        sh = (v - P["rule"]) / eh
        out["shifts"][c] = {nm: dict(median=float(np.nanmedian(sh[i][mz])), min=float(np.nanmin(sh[i][mz])),
                                     max=float(np.nanmax(sh[i][mz]))) for i, nm in enumerate(("field", "u.f", "e.f"))}
    out["Lres"] = {nm: dict(min=float(np.nanmin(Lres[i][mz])), max=float(np.nanmax(Lres[i][mz])),
                            median=float(np.nanmedian(Lres[i][mz]))) for i, nm in enumerate(("field", "u.f", "e.f"))}
    out["drift_6_10"] = {nm: dict(median=float(np.nanmedian(drift[i][mz])), min=float(np.nanmin(drift[i][mz])),
                                  max=float(np.nanmax(drift[i][mz])), n=int(np.isfinite(drift[i][mz]).sum()))
                         for i, nm in enumerate(("field", "u.f", "e.f"))}
    json.dump(out, open("sum_closures.json", "w"), indent=1)
    keys = list(out["fits"]["rule"].keys())
    print(f"{'coefficient':22s} " + " ".join(f"{c:>10s}" for c in CLOS))
    for k in keys:
        print(f"{k:22s} " + " ".join(f"{out['fits'][c][k]:10.4f}" for c in CLOS))
    print("\nshifts of the sums at r <= 0.0519M relative to the rule, in units of the default error (median [min, max])")
    for c in CLOS[1:]:
        print(f"  {c:9s} " + "  ".join(f"{nm} {s['median']:+.2f} [{s['min']:+.2f}, {s['max']:+.2f}]" for nm, s in out["shifts"][c].items()))
    print("last resolved block, L_res/(r/tau_s), r <= 0.0519M: " +
          "  ".join(f"{nm} {s['min']:.1f}-{s['max']:.1f} (median {s['median']:.1f})" for nm, s in out["Lres"].items()))
    print("change of the partial sums between 6 and 10 r/tau_s divided by the change predicted by the matched algebraic"
          " remainder (radii with 10 r/tau_s <= last mode): " +
          "  ".join(f"{nm} median {d['median']:.2f} [{d['min']:.2f}, {d['max']:.2f}] n={d['n']}" for nm, d in out["drift_6_10"].items()))
