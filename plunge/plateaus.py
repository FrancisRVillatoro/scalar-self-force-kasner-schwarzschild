r"""
Regularisation inside the horizon: large-l behaviour of the regularised force modes f^l - B.
With A^{+-} = -+(q^2/r^2) e_x and B_x = -(q^2/2r^2)(d_x r - u_x rdot) (C = D = 0), the remainder must
fall off as 1/((2l-1)(2l+3)); the plateau of P_l = (2l-1)(2l+3)(f^l - B).v for v = u, e checks it.
Also the jump f^+ - f^- against the exact value -(2l+1)(q^2/r^2) e_x.
Modes: full-history runs (l <= 60, Richardson in h) for r >= 0.1; below, l <= 60 from them and
60 < l <= 400 from the late start E (Richardson in N).
Usage: python3 plateaus.py  ->  plateaus.json
"""
import json
import numpy as np
import plunge as P
from modes import Kin, smoothed_gradients, force_modes
from interior_analysis import rich, FULL, LATE, L1

R_FULL = np.array([1.9, 1.5, 1.0, 0.5, 0.1])
R_HYB = np.array([0.01, 0.003, 0.0012])


def reg_modes(f1, f2, ratio, tr, kin, eta, L):
    out = []
    for f in (f1, f2):
        g = smoothed_gradients(dict(np.load(f)), tr, eta, lmax=L)
        fm = force_modes(kin, g)
        out.append((fm["favg"] - kin.B()[:, None, :], fm["jump_err"], fm["jump_exact"]))
    return rich(out[0][0], out[1][0], ratio), out[0][1], out[0][2]


if __name__ == "__main__":
    tr = P.FallFromRest(float(np.load(FULL[0.00625])["r0"]))
    r_all = np.r_[R_FULL, R_HYB]
    eta = tr.eta_of_r(r_all); kin = Kin(tr, eta)
    regF, jF, xF = reg_modes(FULL[0.00625], FULL[0.0125], 2.0, tr, kin, eta, L1)
    regE, jE, xE = reg_modes(LATE["E"][9000], LATE["E"][6750], 9000 / 6750, tr, kin, eta, 400)
    res = []
    for k, r in enumerate(r_all):
        if r in R_FULL:
            reg, jerr, jex, Lk = regF[:, :, k], jF[:, :, k], xF[:, :, k], L1
        else:
            reg = regE[:, :, k].copy(); reg[:, :L1 + 1] = regF[:, :, k]
            jerr, jex, Lk = jE[:, :, k], xE[:, :, k], 400
        l = np.arange(Lk + 1); w = (2 * l - 1) * (2 * l + 3)
        pu = w * (kin.u_con[0, k] * reg[0] + kin.u_con[1, k] * reg[1])
        pe = w * (kin.e_con[0, k] * reg[0] + kin.e_con[1, k] * reg[1])
        ts = float(kin.tau_s[k]); rt = r / ts
        lo = int(max(15, 4 * rt)); hi = int(min(Lk, max(25, 5 * rt)))
        res.append(dict(r=float(r), tau_s=ts, L=Lk, src="full" if Lk == L1 else "hybrid_E",
                        Pu=pu.tolist(), Pe=pe.tolist(), window=[lo, hi],
                        Pu_inf=float(np.median(pu[lo:hi + 1])), Pe_inf=float(np.median(pe[lo:hi + 1])),
                        Pu_spread=float(np.ptp(pu[lo:hi + 1])), Pe_spread=float(np.ptp(pe[lo:hi + 1])),
                        rel_jump_err=float(np.max(np.abs(jerr)) / np.max(np.abs(jex)))))
        e = res[-1]
        print(f"r={r:<7g} tau_s={ts:.3e} r/tau_s={rt:6.1f} window [{lo},{hi}]  P_u tau^2 -> {e['Pu_inf']*ts**2:+.4e} "
              f"(spread {e['Pu_spread']*ts**2:.1e})  P_e tau^2 -> {e['Pe_inf']*ts**2:+.4e} (spread {e['Pe_spread']*ts**2:.1e})"
              f"  max rel jump error {e['rel_jump_err']:.1e}", flush=True)
    json.dump(res, open("plateaus.json", "w"))
