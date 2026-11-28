r"""
Interior part: regularised field and self-force from the horizon down to r = 1.2e-3 M, for the fall from
rest from r*_0 = 40M (M = q = 1).

Modes:
  F : full-history runs (release from rest, static initial data, evolved through the horizon), l <= L1 = 60,
      h = 0.0125 and 0.00625, Richardson-extrapolated (p = 2).
  E : late start, charge created at r = 1.99 with a smooth switch-on of proper duration 1.0, l <= 400,
      N = 6750 and 9000, Richardson-extrapolated.  G (duration 0.8), C (r = 1.9, 0.6) and D (r = 1.5, 0.4)
      are the same with shorter switch-ons; they measure the switch-on transient left in E.
  D : full-history runs for 41 <= l <= 640 in blocks of multipoles (41-80, 81-160, 161-320, 321-480, 481-640),
      step h = 0.375M/l_max of each block and 2h, Richardson-extrapolated (run F640 of the article, d1_modes.npz, read
      with D1_MODES=...; the modes at the 46 radii come from d1_block.py).
Estimates of every sum:
  full      : l <= 60 from F, 60 < l <= 640 from D (default when D1_MODES is given)
  full-only : F alone (l <= 60)
  hybrid    : l <= 60 from F, 60 < l <= 400 from E (late start; kept as a test of the late start)
Field: after removing d1 B1 exactly, the partial sums converge faster than any power of l/(r/tau_s) in the
data (no power-law tail is visible), so the field is the plain partial sum to L* = 8 r/tau_s; spread over
L* = 6, 8, 10 r/tau_s; when L* exceeds the last mode, a geometric extrapolation of the block increments.
Force (FORCE_METHOD=F2, default): the next regularisation parameter F[2] of Heffernan, Ottewill & Wardell
(2012) for L = 0 (Kin.F2, checked against the measured plateaus in f2_check.py) is subtracted exactly,
F[2]/((2l-1)(2l+3)) per mode; the projected remainders on u and e are then summed like the field.
FORCE_METHOD=fit (the input of derived.py): the coefficient of that family is fitted together with B3 on
[c r/tau_s, Lfit], c = 3, 4, 5, with a truncation error P/(4 L).
Error budget (quadrature):
  fit     : field: spread over L* (+ extrapolated remainder); force: spread over the fit windows
  grid    : |Richardson - finest| for F and for E or D (largest of the two)
  history : switch-on transient of the late start beyond l = 60: the larger of |hybrid(E) - hybrid(G)| and
            |hybrid(E) - hybrid(C)|/3, then its envelope over neighbouring radii (the transient oscillates)
Checks reported, not added: hybrid with D, and the ratio max|psi_F - psi_E| / max|psi_E - psi_G|
over L1 - 20 <= l <= L1 (below 1: the memory that E lacks is smaller than the transient already counted).
Field:  r Phi^R = sum_l [psi_l - 1 - d1 B1_l] - fitted B3, B5;  d1 = (1 - E^2)/8 - 1/(2r).
Force:  f^R_x = sum_l [f^l_x - B_x] - fitted B1, B3,  x = (a, b);  invariants u.f and e.f.
Kasner prediction:  Phi^R ~ C/tau_s,  C = -1.011797494e-3;  u.f = q dPhi^R/dtau -> C/tau_s^2.
Usage: python3 interior_analysis.py  ->  interior_results.json, modes_at_eval_L1_60.npz
       FROM_MODES=modes_at_eval_L1_60.npz python3 interior_analysis.py   (same sums from the saved modes)
       FROM_MODES=modes_at_eval_L1_60.npz D1_MODES=d1_modes.npz python3 interior_analysis.py   (adds 'full')
"""
import json
import os
import numpy as np
import plunge as P
from modes import Kin, smoothed_gradients, force_modes, tail_sum, families

C_KASNER = -1.011797494e-3
L1 = int(os.environ.get("L1", 60))      # set L1=25 to use the l <= 25 full-history runs
L = 400
FULL = {0.00625: f"full_h0.00625_L{L1}_rmin0.001.npz", 0.0125: f"full_h0.0125_L{L1}_rmin0.001.npz"}
LATE = {"E": {9000: "int_rs1.99_sw1_L400_N9000_rmin0.001.npz", 6750: "int_rs1.99_sw1_L400_N6750_rmin0.001.npz"},
        "G": {9000: "int_rs1.99_sw0.8_L400_N9000_rmin0.001.npz", 6750: "int_rs1.99_sw0.8_L400_N6750_rmin0.001.npz"},
        "C": {9000: "int_rs1.9_sw0.6_L400_N9000_rmin0.001.npz", 6750: "int_rs1.9_sw0.6_L400_N6750_rmin0.001.npz"},
        "D": {8500: "int_rs1.5_sw0.4_L400_N8500_rmin0.001.npz", 6400: "int_rs1.5_sw0.4_L400_N6400_rmin0.001.npz"}}
R_EVAL = np.geomspace(1.9, 1.2e-3, 46)


def modes_at(fname, tr, eta_e, kin, lmax):
    d = dict(np.load(fname))
    g = smoothed_gradients(d, tr, eta_e, lmax=lmax)
    fm = force_modes(kin, g)
    reg = fm["favg"] - kin.B()[:, None, :]
    return g["psi"], reg


def rich(x1, x2, ratio):
    """Richardson with x1 on the finer grid; ratio = coarse/fine step."""
    return x1 + (x1 - x2) / (ratio**2 - 1)


def partial_sum_est(y, rt, Lmax):
    """sum of y_l up to L* = c rt (c = 6, 8, 10), with L* capped at Lmax; when capped, the remainder is
    extrapolated geometrically from the last two increments over blocks of width rt.  Returns the value at
    c = 8, the half-spread over c, and the largest extrapolated remainder."""
    S = np.cumsum(y[:Lmax + 1])
    w = max(1, int(round(rt)))
    vals, tails = [], []
    for c in (6.0, 8.0, 10.0):
        Ls = int(round(c * rt))
        if Ls <= Lmax:
            vals.append(S[Ls]); tails.append(0.0)
            continue
        if Lmax - 2 * w < 3 * rt:
            return np.nan, np.nan, np.nan
        d1, d0 = S[Lmax] - S[Lmax - w], S[Lmax - w] - S[Lmax - 2 * w]
        rho = d1 / d0 if d0 != 0 else 0.0
        if 0.0 < rho < 0.9:
            # remaining blocks up to c rt counted with ratio rho, the rest of the geometric series as well
            tail = d1 * rho / (1.0 - rho)
        else:
            tail = abs(d1)                      # no clean geometric decay: charge one block as error only
            vals.append(S[Lmax]); tails.append(tail)
            continue
        vals.append(S[Lmax] + tail); tails.append(abs(tail))
    vals = np.array(vals)
    return vals[1], 0.5 * np.ptp(vals) + max(tails), max(tails)


def field_sum(dpsi, r, rt, E, Bf, Lmax):
    """sum of psi_l - 1 with d1 B1 (zero-sum, exact coefficient) removed; plain partial sums to c r/tau_s."""
    d1 = (1 - E**2) / 8 - 1 / (2 * r)
    y = dpsi[:Lmax + 1] - d1 * Bf[:Lmax + 1, 0]
    v, e, _ = partial_sum_est(y, rt, Lmax)
    return v, e


FORCE_METHOD = os.environ.get("FORCE_METHOD", "F2")   # "F2": next parameter subtracted exactly; "fit": P fitted
W2 = (2 * np.arange(L + 1) - 1) * (2 * np.arange(L + 1) + 3)


def force_sum_F2(y, rt, Lmax):
    """projected force modes with B and F[2]/((2l-1)(2l+3)) removed: plain partial sums like the field."""
    v, e, _ = partial_sum_est(y, rt, Lmax)
    return v, e


def force_windows(rt, Lmax):
    """fit windows for the force; for the full-history modes near the horizon (r/tau_s < 3.5) the force modes
    above l ~ 30 are not resolved (plateaus.json), so the fits stop at l = 20, 25, 30 there."""
    out = []
    if Lmax <= 100:
        Lfs = (20, 25, 30) if rt < 3.5 else (Lmax - 10, Lmax - 5, Lmax)
    else:
        Lfs = (200, 250, 300)
    for c in (3.0, 4.0, 5.0):
        lf = max(6, int(np.ceil(c * rt)))
        for Lf in Lfs:
            if Lf - lf < (10 if Lmax <= 100 else 40):
                continue
            for nf in (1, 2):
                out.append((lf, Lf, nf))
    return out


def force_sum(reg, rt, Bf, Lmax):
    """sum of f^l - B with the zero-sum families B1 (and B3) fitted in the plateau region l >= c r/tau_s."""
    vals = np.array([tail_sum(reg[:Lmax + 1], lf, Lf, nf, Bf) for lf, Lf, nf in force_windows(rt, Lmax)])
    if vals.size == 0:
        return np.nan, np.nan
    return np.median(vals), 0.5 * np.ptp(vals)


if __name__ == "__main__":
    src = os.environ.get("FROM_MODES")
    if src:
        # redo every sum from the mode values saved at the evaluation points (no raw runs needed)
        z = np.load(src)
        tr = P.FallFromRest(float(z["r0"]))
        assert np.allclose(z["r"], R_EVAL)
        psiF = dict(best=z["psiF_best"], fine=z["psiF_fine"]); regF = dict(best=z["regF_best"], fine=z["regF_fine"])
        psiL = {k: dict(best=z[f"psi{k}_best"], fine=z[f"psi{k}_fine"]) for k in LATE}
        regL = {k: dict(best=z[f"reg{k}_best"], fine=z[f"reg{k}_fine"]) for k in LATE}
    else:
        tr = P.FallFromRest(float(np.load(FULL[0.00625])["r0"]))
    eta_e = tr.eta_of_r(R_EVAL)
    kin = Kin(tr, eta_e)
    rt = R_EVAL / kin.tau_s
    d1src = os.environ.get("D1_MODES", "")
    LD = L
    if d1src:
        zd = np.load(d1src)
        assert np.allclose(zd["R_EVAL"], R_EVAL) and int(zd["ells"][0]) <= L1 + 1
        LD, l0 = int(zd["ells"][-1]), int(zd["ells"][0])
        psiD, regD = {}, {}
        for mesh, (p, g) in (("best", (rich(zd["psi_f"], zd["psi_c"], 2.0), rich(zd["reg_f"], zd["reg_c"], 2.0))),
                             ("fine", (zd["psi_f"], zd["reg_f"]))):
            psiD[mesh] = np.full((LD + 1, R_EVAL.size), np.nan); psiD[mesh][l0:] = p
            regD[mesh] = np.full((2, LD + 1, R_EVAL.size), np.nan); regD[mesh][:, l0:] = g
    Bf = families(max(L, LD))
    W2 = (2 * np.arange(max(L, LD) + 1) - 1) * (2 * np.arange(max(L, LD) + 1) + 3)
    PU, PE = kin.F2()
    if not src:
        pF, rF = {}, {}
        for h, f in FULL.items():
            pF[h], rF[h] = modes_at(f, tr, eta_e, kin, L1)
        psiF = dict(best=rich(pF[0.00625], pF[0.0125], 2.0), fine=pF[0.00625])
        regF = dict(best=rich(rF[0.00625], rF[0.0125], 2.0), fine=rF[0.00625])
        psiL, regL = {}, {}
        for hist, fs in LATE.items():
            Ns = sorted(fs, reverse=True)
            pp, rr = {}, {}
            for N in Ns:
                pp[N], rr[N] = modes_at(fs[N], tr, eta_e, kin, L)
            psiL[hist] = dict(best=rich(pp[Ns[0]], pp[Ns[1]], Ns[0] / Ns[1]), fine=pp[Ns[0]])
            regL[hist] = dict(best=rich(rr[Ns[0]], rr[Ns[1]], Ns[0] / Ns[1]), fine=rr[Ns[0]])
            print(f"loaded late start {hist}", flush=True)

    def hyb(low, high):
        x = high.copy(); x[..., :L1 + 1] = low[..., :L1 + 1]; return x

    out = []
    for k, r in enumerate(R_EVAL):
        uc, ec = kin.u_con[:, k], kin.e_con[:, k]
        rec = dict(r=float(r), tau_s=float(kin.tau_s[k]), rt=float(rt[k]))

        def sums(ps, rg, mode):
            Lmax = {"full": L1, "hyb": L, "fh": LD}[mode]
            S, eS = field_sum(ps - 1.0, r, rt[k], tr.E, Bf, Lmax)
            if FORCE_METHOD == "F2":
                n = rg.shape[1]
                yu = uc[0] * rg[0] + uc[1] * rg[1] - PU[k] / W2[:n]
                ye = ec[0] * rg[0] + ec[1] * rg[1] - PE[k] / W2[:n]
                fu, efu = force_sum_F2(yu, rt[k], Lmax); fe, efe = force_sum_F2(ye, rt[k], Lmax)
                return np.array([S / r, fu, fe]), np.array([eS / r, efu, efe])
            fa, efa = force_sum(rg[0], rt[k], Bf, Lmax); fb, efb = force_sum(rg[1], rt[k], Bf, Lmax)
            return (np.array([S / r, uc[0] * fa + uc[1] * fb, ec[0] * fa + ec[1] * fb]),
                    np.array([eS / r, np.hypot(uc[0] * efa, uc[1] * efb), np.hypot(ec[0] * efa, ec[1] * efb)]))

        # full-only
        v0, fit0 = sums(psiF["best"][:, k], regF["best"][:, :, k], "full")
        if np.isfinite(v0[0]) or np.isfinite(v0[1]):
            vf, _ = sums(psiF["fine"][:, k], regF["fine"][:, :, k], "full")
            g0 = np.abs(vf - v0)
            rec["full_only"] = dict(val=v0.tolist(), fit=fit0.tolist(), grid=g0.tolist(),
                                    err=np.hypot(fit0, g0).tolist())
        # hybrid with E (and alternatives)
        ps = hyb(psiF["best"][:, k], psiL["E"]["best"][:, k])
        rg = hyb(regF["best"][:, :, k], regL["E"]["best"][:, :, k])
        v, fit = sums(ps, rg, "hyb")
        alts = {}
        alts["F_fine"] = sums(hyb(psiF["fine"][:, k], psiL["E"]["best"][:, k]),
                              hyb(regF["fine"][:, :, k], regL["E"]["best"][:, :, k]), "hyb")[0]
        alts["E_fine"] = sums(hyb(psiF["best"][:, k], psiL["E"]["fine"][:, k]),
                              hyb(regF["best"][:, :, k], regL["E"]["fine"][:, :, k]), "hyb")[0]
        for hname in ("G", "C", "D"):
            alts["hist_" + hname] = sums(hyb(psiF["best"][:, k], psiL[hname]["best"][:, k]),
                                         hyb(regF["best"][:, :, k], regL[hname]["best"][:, :, k]), "hyb")[0]
        grid = np.maximum(np.abs(alts["F_fine"] - v), np.abs(alts["E_fine"] - v))
        hist = np.maximum(np.abs(alts["hist_G"] - v), np.abs(alts["hist_C"] - v) / 3.0)
        err = np.sqrt(fit**2 + grid**2 + hist**2)
        sel = slice(max(13, L1 - 20), L1 + 1)
        ratio = float(np.abs(psiF["best"][sel, k] - psiL["E"]["best"][sel, k]).max() /
                      np.abs(psiL["E"]["best"][sel, k] - psiL["G"]["best"][sel, k]).max())
        rec["hybrid"] = dict(val=v.tolist(), fit=fit.tolist(), grid=grid.tolist(), hist=hist.tolist(),
                             err=err.tolist(), memory_ratio=ratio,
                             alts={kk: vv.tolist() for kk, vv in alts.items()})
        if d1src:
            # full history: F for l <= L1, D above, last mode LD; no switch-on transient
            def fh(Fm, Dm):
                ps = psiD[Dm][:, k].copy(); ps[:L1 + 1] = psiF[Fm][:L1 + 1, k]
                rg = regD[Dm][:, :, k].copy(); rg[:, :L1 + 1] = regF[Fm][:, :L1 + 1, k]
                return sums(ps, rg, "fh")
            vh, fith = fh("best", "best")
            gF = np.abs(fh("fine", "best")[0] - vh); gD = np.abs(fh("best", "fine")[0] - vh)
            gridh = np.maximum(gF, gD)
            rec["full"] = dict(val=vh.tolist(), fit=fith.tolist(), grid=gridh.tolist(), gridF=gF.tolist(),
                               gridD=gD.tolist(), err=np.hypot(fith, gridh).tolist())
        out.append(rec)
    # the transient of a late start oscillates in time, so |E - G| can vanish by accident at one radius:
    # use its envelope over each radius and its two neighbours, and recompute the hybrid totals
    H = np.array([p["hybrid"]["hist"] for p in out])
    Henv = np.array([H[max(0, i - 1):i + 2].max(axis=0) for i in range(len(out))])
    for p, he in zip(out, Henv):
        h = p["hybrid"]
        h["hist"] = he.tolist()
        h["err"] = np.sqrt(np.array(h["fit"])**2 + np.array(h["grid"])**2 + he**2).tolist()
    for rec in out:
        r = rec["r"]; v = np.array(rec["hybrid"]["val"]); err = np.array(rec["hybrid"]["err"])
        fit = np.array(rec["hybrid"]["fit"]); grid = np.array(rec["hybrid"]["grid"]); hist = np.array(rec["hybrid"]["hist"])
        alts = rec["hybrid"]["alts"]; ratio = rec["hybrid"]["memory_ratio"]
        ts = rec["tau_s"]; sC = ts / C_KASNER; sC2 = ts**2 / C_KASNER
        line = f"r={r:.4e} tau_s={ts:.3e} r/tau={rec['rt']:6.2f} |"
        if "full_only" in rec:
            fo = rec["full_only"]
            line += (f" F: Phi*tau/C={fo['val'][0]*sC:.4f}(+-{fo['err'][0]*abs(sC):.1e})"
                     f" uf*tau^2/C={fo['val'][1]*sC2:.4f}(+-{fo['err'][1]*abs(sC2):.1e}) |")
        line += (f" H: Phi*tau/C={v[0]*sC:.4f}(+-{err[0]*abs(sC):.1e}; fit {fit[0]*abs(sC):.0e} grid "
                 f"{grid[0]*abs(sC):.0e} hist {hist[0]*abs(sC):.0e}; C-check {abs(alts['hist_C'][0]-v[0])*abs(sC):.0e}"
                 f" mem {ratio:.2f})  uf*tau^2/C={v[1]*sC2:.4f}(+-{err[1]*abs(sC2):.1e})  e.f={v[2]:+.4e}(+-{err[2]:.1e})")
        print(line, flush=True)
    json.dump(dict(points=out, E=tr.E, r0=tr.r0, C=C_KASNER, L1=L1, L=L, LD=LD, D1=os.path.basename(d1src)),
              open(os.environ.get("OUT", "interior_results.json"), "w"), indent=1)
    # mode values at the evaluation points (enough to redo every sum without the raw runs)
    if os.environ.get("SAVE_MODES", "1") == "1" and not src:
        np.savez_compressed(f"modes_at_eval_L1_{L1}.npz", r=R_EVAL, tau_s=kin.tau_s, u_con=kin.u_con, e_con=kin.e_con,
                            E=tr.E, r0=tr.r0, psiF_best=psiF["best"], psiF_fine=psiF["fine"], regF_best=regF["best"],
                            regF_fine=regF["fine"],
                            **{f"psi{k}_{v}": psiL[k][v] for k in psiL for v in ("best", "fine")},
                            **{f"reg{k}_{v}": regL[k][v] for k in regL for v in ("best", "fine")})
