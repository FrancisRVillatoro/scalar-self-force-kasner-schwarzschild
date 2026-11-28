r"""
Exterior part: regularised self-force for the fall from rest from r*_0 = 40M and comparison with
Barack and Burko (2000), Fig. 4B (digitised, bb_digitized.py).

For each resolution h the per-mode quantities are smoothed along the worldline (modes.smoothed_gradients),
the regularised modes  f^l_x - B_x  are formed, Richardson-extrapolated in h (p = 2) with the two finest
runs, and summed with a tail fit of the zero-sum families B^(1), B^(3) over l in [lfit, Lfit].
Uncertainty = spread over (lfit, Lfit, nfam) (+) |extrapolated - finest| (grid).
Usage: python3 exterior_analysis.py ext_h0.025_L25.npz ext_h0.0125_L25.npz ext_h0.00625_L25.npz
"""
import sys, json
import numpy as np
import plunge as P
from modes import Kin, smoothed_gradients, force_modes, tail_sum, families
from bb_digitized import R as R_BB, FT, FR, FR_MIN

R_EVAL = np.array([30.0, 25.0, 20.0, 15.0, 12.0, 10.0, 8.0, 7.0, 6.0, 5.0, 4.5, 4.0, 3.6, 3.3, 3.0, 2.7,
                   2.5, 2.3, 2.2, 2.1, 2.05, 2.02, 2.01, 2.005])


def regularised_modes(fname, tr, eta_e, kin, L):
    d = dict(np.load(fname))
    g = smoothed_gradients(d, tr, eta_e, lmax=L)
    fm = force_modes(kin, g)
    B = kin.B()
    reg = fm["favg"] - B[:, None, :]                    # (2, L+1, n), components (a, b)
    psi = g["psi"]
    return reg, psi, float(d["h"])


def to_bb(kin, fa, fb):
    fU = -fa; fv = -fb
    fu = (kin.a - 4.0) / 4.0 * fU
    return fu + fv, fv - fu


def summed(reg, kin, L, lfits=(8, 10), Lfits=(16, 18, 20), nfams=(1, 2)):
    Bf = families(L)
    n = reg.shape[2]
    vals = []
    for lf in lfits:
        for Lf in Lfits:
            for nf in nfams:
                fa = np.array([tail_sum(reg[0, :, k], lf, Lf, nf, Bf) for k in range(n)])
                fb = np.array([tail_sum(reg[1, :, k], lf, Lf, nf, Bf) for k in range(n)])
                vals.append(np.array([fa, fb]))
    vals = np.array(vals)                               # (nvar, 2, n)
    return np.median(vals, axis=0), 0.5 * np.ptp(vals, axis=0)


if __name__ == "__main__":
    files = sys.argv[1:]
    d0 = dict(np.load(files[0]))
    tr = P.FallFromRest(float(d0["r0"]))
    eta_e = tr.eta_of_r(R_EVAL)
    kin = Kin(tr, eta_e)
    L = 25
    RM = {}
    for f in files:
        reg, psi, h = regularised_modes(f, tr, eta_e, kin, L)
        RM[h] = reg
    hs = sorted(RM.keys())                              # increasing h
    h1, h2 = hs[0], hs[1]                               # finest, next
    rich = RM[h1] + (RM[h1] - RM[h2]) / ((h2 / h1)**2 - 1)
    best, sp_fit = summed(rich, kin, L)
    fine, _ = summed(RM[h1], kin, L)
    err = np.sqrt(sp_fit**2 + (best - fine)**2)
    ft, fr = to_bb(kin, best[0], best[1])
    et, er = to_bb(kin, err[0], err[1])
    et, er = np.abs(et), np.abs(er)
    ftf, frf = to_bb(kin, fine[0], fine[1])
    # observed order with three resolutions (summed values)
    order = None
    if len(hs) >= 3:
        s = [summed(RM[h], kin, L)[0] for h in hs[:3]]
        with np.errstate(all="ignore"):
            order = np.log2(np.abs((s[2] - s[1]) / (s[1] - s[0])))
    print(f"{'r':>6} {'f_t':>12} {'err':>8} {'f_r*':>12} {'err':>8} | {'BB f_t':>8} {'BB f_r*':>8} | order(t,r*)")
    out = []
    for k, rr in enumerate(R_EVAL):
        bb = ""
        j = np.where(np.isclose(R_BB, rr))[0]
        if j.size:
            bb = f"{FT[j[0]]*1e4:+8.3f} {FR[j[0]]*1e4:+8.3f}"
        else:
            bb = " " * 17
        o = ""
        if order is not None:
            o = f"{order[0, k]:5.2f} {order[1, k]:5.2f}"
        print(f"{rr:6.3f} {ft[k]*1e4:+12.5f} {et[k]*1e4:8.1e} {fr[k]*1e4:+12.5f} {er[k]*1e4:8.1e} | {bb} | {o}")
        out.append(dict(r=rr, ft=ft[k], ft_err=et[k], fr=fr[k], fr_err=er[k], ft_fine=ftf[k], fr_fine=frf[k],
                        ua_f=float((kin.u_con[:, k] * best[:, k]).sum()), e_f=float((kin.e_con[:, k] * best[:, k]).sum())))
    json.dump(dict(points=out, hs=hs), open("exterior_results.json", "w"), indent=1)
