r"""
Plateau test of the regularization parameters inside the horizon with the full-history modes (F60 for l <= 60,
D1 above): Pi^u_l = (2l-1)(2l+3) u.(f^l - B) and Pi^e_l the same with e, divided by u.F[2] and e.F[2], at eight
of the 46 interior radii.  A mode counts as resolved while the change of Pi_l between the Richardson
extrapolation and the finest grids stays below 2% of u.F[2] (e.F[2]); the curves stop at the first l from which
five consecutive modes fail.  Medians of the ratios in windows of l tau_s/r.
Usage: python3 plateaus_interior.py  ->  plateaus_interior.json (stdout: log)
"""
import json
import numpy as np
from resum_lib import Plunge, FullHistory

RADII = (1.9, 1.5, 1.0, 0.5, 0.1, 0.01, 0.003, 0.0012)
WINDOWS = ((4.0, 5.0), (6.0, 8.0), (8.0, 10.0))


def last_resolved(rel, lmin=2, run=5, tol=0.02):
    bad = rel > tol
    for l in range(lmin, rel.size - run):
        if bad[l:l + run].all():
            return l - 1
    return rel.size - 1


if __name__ == "__main__":
    pl = Plunge()
    fh = FullHistory(pl)
    r, rt = pl.r, pl.rt
    l = np.arange(fh.W2.size)
    ps_b, rg_b = fh.arrays("best", "best")
    ps_f, rg_f = fh.arrays("fine", "fine")
    out = []
    for x in RADII:
        k = int(np.argmin(np.abs(r - x)))
        rec = dict(r=float(r[k]), tau_s=float(pl.ts[k]), rt=float(rt[k]), Pu_th=float(pl.PU[k]), Pe_th=float(pl.PE[k]))
        for key, vec, th in (("u", pl.uc[:, k], pl.PU[k]), ("e", pl.ec[:, k], pl.PE[k])):
            Pb = fh.W2 * (vec[0] * rg_b[0][:, k] + vec[1] * rg_b[1][:, k])
            Pf = fh.W2 * (vec[0] * rg_f[0][:, k] + vec[1] * rg_f[1][:, k])
            rel = np.abs(Pb - Pf) / abs(th)
            Lc = last_resolved(rel)
            rec[f"P{key}"] = (Pb / th).tolist()
            rec[f"L{key}"] = int(Lc)
            for lo, hi in WINDOWS:
                m = (l / rt[k] >= lo) & (l / rt[k] <= hi) & (l <= Lc) & (l >= 2)
                rec[f"P{key}_{lo:g}_{hi:g}"] = float(np.median((Pb / th)[m])) if m.sum() >= 3 else None
        out.append(rec)
        print(f"r={rec['r']:.4g} (r/tau_s {rec['rt']:.2f}): resolved up to l={rec['Lu']} (u), {rec['Le']} (e), "
              f"l tau/r = {rec['Lu']/rt[k]:.1f}, {rec['Le']/rt[k]:.1f}; medians in l tau/r windows "
              + "; ".join(f"[{lo:g},{hi:g}] u {rec[f'Pu_{lo:g}_{hi:g}']} e {rec[f'Pe_{lo:g}_{hi:g}']}" for lo, hi in WINDOWS))
    json.dump(out, open("plateaus_interior.json", "w"), indent=1)
