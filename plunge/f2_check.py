r"""
Check of the next regularisation parameter for radial geodesics against the measured plateaus.

Heffernan, Ottewill & Wardell (2012), scalar case, Eqs. (5.30)-(5.31), with L = 0 (elliptic integrals = pi/2):
  F_t[2] = (q^2/4r^2) E rdot (3(1 - E^2) - 20M/r)
  F_r[2] = (q^2/4r^2) [ (3E^4 - 5E^2 + 24E^2 M/r)/f + 2 - 16M/r ],     f = 1 - 2M/r,
entering the l-modes as F_a[2]/((2l-1)(2l+3)).  Projected on u and on the unit normal e (e.dr = E, u.dr = rdot):
  P^u = u.F[2] = -(q^2/2r^2) rdot (rdot^2 + 6M/r),      P^e = e.F[2] = (q^2/4r^2) E (rdot^2 + 2M/r),
regular at the horizon, so they continue inside; covariantly F_x[2] = -P^u u_x + P^e e_x.
The measured plateau P_l = (2l-1)(2l+3)(f^l - B).v must tend to P^v; the remainder after subtracting it,
R_l = (2l-3)(2l+5)(P_l - P^v), must then tend to a constant (the next parameter, F[4]).
Usage: python3 f2_check.py  ->  f2_check.json
Quick path without the run files (exterior modes saved by exterior_F2.py):
  EXT_MODES=ext_modes_at_eval.npz python3 f2_check.py
"""
import json
import numpy as np
import plunge as P
from modes import Kin, smoothed_gradients, force_modes
from interior_analysis import rich

M = 1.0


def F2_proj(kin):
    rd, E, r = kin.rdot, kin.E, kin.r
    Pu = -(rd / (2 * r**2)) * (rd**2 + 6 * M / r)
    Pe = (E / (4 * r**2)) * (rd**2 + 2 * M / r)
    return Pu, Pe


def F2_tr(kin):
    """HOW components (t, r) for L = 0, exterior only (for the cross-check of the projections)."""
    rd, E, r, f = kin.rdot, kin.E, kin.r, kin.f
    Ft = E * rd * (3 * (1 - E**2) - 20 * M / r) / (4 * r**2)
    Fr = ((3 * E**4 - 5 * E**2 + 24 * E**2 * M / r) / f + 2 - 16 * M / r) / (4 * r**2)
    return Ft, Fr


if __name__ == "__main__":
    import os
    EXT_MODES = os.environ.get("EXT_MODES", "")
    out = dict(interior=[], exterior=[])
    tr = P.FallFromRest(float(np.load(EXT_MODES or "full_h0.00625_L60_rmin0.001.npz")["r0"]))
    # interior: plateaus measured in plateaus.json
    pl = json.load(open("plateaus.json"))
    print("interior: measured plateau (window median) vs P[2] theory, both times tau_s^2")
    for e in pl:
        kin = Kin(tr, tr.eta_of_r(np.array([e["r"]])))
        Pu, Pe = (float(x[0]) for x in F2_proj(kin))
        eE = float((kin.e_con * kin.dr).sum(axis=0)[0]); uE = float(kin.rdot_check[0])
        lo, hi = e["window"]
        l = np.arange(len(e["Pu"]))
        Ru = (2 * l - 3) * (2 * l + 5) * (np.array(e["Pu"]) - Pu)
        Re = (2 * l - 3) * (2 * l + 5) * (np.array(e["Pe"]) - Pe)
        t2 = e["tau_s"]**2
        rec = dict(r=e["r"], tau_s=e["tau_s"], Pu_meas=e["Pu_inf"], Pu_spread=e["Pu_spread"], Pu_th=Pu,
                   Pe_meas=e["Pe_inf"], Pe_spread=e["Pe_spread"], Pe_th=Pe, e_dot_dr=eE, E=kin.E, u_dot_dr=uE,
                   rdot=float(kin.rdot[0]), window=[lo, hi], Ru=Ru.tolist(), Re=Re.tolist())
        out["interior"].append(rec)
        print(f"  r={e['r']:<7g} tau^2 P^u: meas {e['Pu_inf']*t2:8.4f} (+-{0.5*e['Pu_spread']*t2:.3f})  th {Pu*t2:8.4f}"
              f"   tau^2 P^e: meas {e['Pe_inf']*t2:7.4f} (+-{0.5*e['Pe_spread']*t2:.4f})  th {Pe*t2:7.4f}"
              f"   [e.dr - E = {eE - kin.E:+.1e}]")
    # exterior: plateaus from the exterior runs (l <= 25, Richardson in h with the two finest runs available)
    R_EXT = np.array([12.0, 6.0, 4.0, 3.0, 2.5, 2.2])
    eta = tr.eta_of_r(R_EXT); kin = Kin(tr, eta)
    pair = ("0.003125", "0.00625") if (EXT_MODES or os.path.exists("ext_h0.003125_L25.npz")) else ("0.00625", "0.0125")
    out["ext_pair"] = [float(x) for x in pair]
    print(f"exterior runs: Richardson with h = {pair[0]}, {pair[1]}")
    regs = []
    if EXT_MODES:
        z = np.load(EXT_MODES)
        idx = [int(np.argmin(abs(z["R"] - x))) for x in R_EXT]
        assert np.allclose(z["R"][idx], R_EXT)
        regs = [z["reg_" + h][:, :, idx] for h in pair]
    for h in (() if EXT_MODES else pair):
        g = smoothed_gradients(dict(np.load(f"ext_h{h}_L25.npz")), tr, eta, lmax=25)
        fm = force_modes(kin, g)
        regs.append(fm["favg"] - kin.B()[:, None, :])
    reg = rich(regs[0], regs[1], 2.0)
    Pu, Pe = F2_proj(kin); Ft, Fr = F2_tr(kin)
    # cross-check of the projection algebra with the (t, r) components: u^t = E/f, u^r = rdot; e^t = rdot/f, e^r = E
    Pu_tr = (kin.E / kin.f) * Ft + kin.rdot * Fr
    Pe_tr = (kin.rdot / kin.f) * Ft + kin.E * Fr
    l = np.arange(26); w = (2 * l - 1) * (2 * l + 3)
    print("exterior: P_l = (2l-1)(2l+3)(f^l - B).v at l = 8, 12, 16, 20 vs P[2] theory")
    for k, r in enumerate(R_EXT):
        pu = w * (kin.u_con[0, k] * reg[0, :, k] + kin.u_con[1, k] * reg[1, :, k])
        pe = w * (kin.e_con[0, k] * reg[0, :, k] + kin.e_con[1, k] * reg[1, :, k])
        out["exterior"].append(dict(r=float(r), Pu=pu.tolist(), Pe=pe.tolist(), Pu_th=float(Pu[k]), Pe_th=float(Pe[k]),
                                    Pu_tr=float(Pu_tr[k]), Pe_tr=float(Pe_tr[k])))
        print(f"  r={r:<5g} P^u: " + " ".join(f"{pu[x]:+.4e}" for x in (8, 12, 16, 20)) + f"  th {Pu[k]:+.4e} (t,r: {Pu_tr[k]:+.4e})"
              f" | P^e: " + " ".join(f"{pe[x]:+.4e}" for x in (8, 12, 16, 20)) + f"  th {Pe[k]:+.4e} (t,r: {Pe_tr[k]:+.4e})")
    json.dump(out, open("f2_check.json", "w"), indent=1)
