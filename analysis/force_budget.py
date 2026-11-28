r"""
C4: error budget of the field and of the two projections of the force, sensitivity of the sums to the splice,
the meshes, the cut and the last mode, and the closure of the sums.

(a) Budget of the full-history sums (F60 for l <= 60, D1 above) of tau Phi^R/(Cq), tau^2 u.f/(Cq^2) and e.f at
    ten radii: truncation (half-range over L* = 6, 8, 10 r/tau_s), mesh (largest of the changes with the finest
    grid of F60 and of D1), total in quadrature.
(b) One factor at a time from the default realization: F60 finest mesh, D1 finest mesh, splice at l = 40 or 50,
    cut 6 or 10 r/tau_s, last mode 400 or 300; changes of the three sums in units of their total error.
(c) For a remainder proportional to 1/D4(l) = 1/[(2l-3)(2l-1)(2l+3)(2l+5)], the form expected after
    subtracting F[2], the ratio of the half-range of the partial sums over the three cuts to the remainder
    beyond the central cut (computed exactly).  The closures of the sums are compared in sum_closures.py.
Usage: python3 force_budget.py  ->  force_budget.json (stdout: log)
"""
import json
import numpy as np
from resum_lib import Plunge, FullHistory, plunge_defaults, C_K

R_TAB = [0.0719, 0.0518, 0.044, 0.0317, 0.0194, 0.0101, 0.00524, 0.0032, 0.00196, 0.0012]


def D4(l):
    l = np.asarray(l, float)
    return (2 * l - 3) * (2 * l - 1) * (2 * l + 3) * (2 * l + 5)


def tail4(L, Lend=200000):
    l = np.arange(L + 1, Lend + 1)
    return float(np.sum(1.0 / D4(l))) + 1.0 / (48.0 * Lend**3)


if __name__ == "__main__":
    pl = Plunge()
    fh = FullHistory(pl)
    dval, derr, dsrc, res = plunge_defaults()
    r, ts, rt = pl.r, pl.ts, pl.rt
    ks = [int(np.argmin(np.abs(r - x))) for x in R_TAB]
    P = res["points"]
    out = dict(radii=[float(r[k]) for k in ks], budget={}, sensitivity={}, closure={})
    # ---------------- (a) budget
    print("(a) budget of the full-history sums: tau Phi/(Cq) and tau^2 u.f/(Cq^2) in 1e-3; e.f in percent of |e.f|")
    print(f"{'r/M':>8} | {'trunc':>6} {'meshF':>6} {'meshD':>6} {'total':>6} | {'trunc':>6} {'meshF':>6} {'meshD':>6} "
          f"{'total':>6} | {'trunc':>6} {'meshF':>6} {'meshD':>6} {'total':>6}")
    for k in ks:
        h = P[k]["full"]; row = {}
        for i, nm in ((0, "field"), (1, "uf"), (2, "ef")):
            sc = (ts[k] / abs(C_K) * 1e3, ts[k]**2 / abs(C_K) * 1e3, 100.0 / abs(h["val"][2]))[i]
            row[nm] = dict(trunc=h["fit"][i] * sc, meshF=h["gridF"][i] * sc, meshD=h["gridD"][i] * sc,
                           mesh=h["grid"][i] * sc, total=h["err"][i] * sc)
        out["budget"][f"{r[k]:.5f}"] = row
        print(f"{r[k]:8.5f} | " + " | ".join(f"{row[nm]['trunc']:6.2f} {row[nm]['meshF']:6.2f} {row[nm]['meshD']:6.2f} "
                                             f"{row[nm]['total']:6.2f}" for nm in ("field", "uf", "ef")))
    # ---------------- (b) sensitivity
    base = dict(Fm="best", Dm="best", Ls=60, c=8.0, Lmax=640)
    v0, _, _ = fh.sums(**base)
    steps = [("F60 finest", dict(Fm="fine")), ("D1 finest", dict(Dm="fine")), ("splice 40", dict(Ls=40)),
             ("splice 50", dict(Ls=50)), ("cut 6", dict(c=6.0)), ("cut 10", dict(c=10.0)), ("Lmax 400", dict(Lmax=400)),
             ("Lmax 300", dict(Lmax=300))]
    sens = {}
    for lab, ch in steps:
        v, _, _ = fh.sums(**{**base, **ch})
        sens[lab] = (v - v0) / derr                                 # (3, 46) in units of the total error
    print("\n(b) one factor at a time: change / total error (field, u.f, e.f)")
    print(f"{'r/M':>8} | " + " | ".join(f"{lab:>16s}" for lab, _ in steps))
    for k in ks:
        print(f"{r[k]:8.5f} | " + " | ".join(
            " ".join(f"{sens[lab][i, k]:+5.2f}" if np.isfinite(sens[lab][i, k]) else "  nan" for i in range(3)) for lab, _ in steps))
        out["sensitivity"][f"{r[k]:.5f}"] = {lab: [float(sens[lab][i, k]) for i in range(3)] for lab, _ in steps}
    m = r <= 0.0519
    print("max |change|/error over r <= 0.0519M:")
    summ = {}
    for lab, _ in steps:
        mx = [float(np.nanmax(np.abs(sens[lab][i][m]))) for i in range(3)]
        summ[lab] = mx
        print(f"  {lab:12s} field {mx[0]:.2f}  u.f {mx[1]:.2f}  e.f {mx[2]:.2f}")
    out["sensitivity_max"] = summ
    # ---------------- (c) closure
    ratio_cut = None
    for rtt in (10.0, 30.0, 60.0):
        Lc = [int(round(c * rtt)) for c in (6, 8, 10)]
        T = [tail4(L) for L in Lc]
        H = 0.5 * (T[0] - T[2])
        print(f"\n(c) algebraic tail 1/D4: r/tau_s = {rtt:g}: half-range over cuts / remainder beyond 8 r/tau_s = {H / T[1]:.3f}")
        ratio_cut = H / T[1]
    out["closure"]["halfrange_over_tail"] = ratio_cut
    json.dump(out, open("force_budget.json", "w"), indent=1)
