r"""
Exterior force revisited with the next regularisation parameter F[2] subtracted exactly (Kin.F2, as inside).
Runs: ext_h{0.0125, 0.00625, 0.003125}_L25.npz (full history, l <= 25).  Two Richardson pairs (p = 2):
best = (0.003125, 0.00625), previous = (0.00625, 0.0125).  After subtracting F[2]/((2l-1)(2l+3)) the modes
fall faster than any power accessible here, so the force is the plain partial sum up to L*:
value at L* = LSTAR[1], error = half-spread over LSTAR (+) |best - previous pair| (+) |best - finest run|.
The force modes above l ~ 13 (h = 0.00625) and l ~ 20 (h = 0.003125) are not resolved near the horizon, so
L* stays below that.  Comparison with Barack & Burko (2000), Fig. 4B, and with the fitted-tail estimate of exterior_analysis.py.
Extra checks stored in the json:
  - u.f against q dPhi^R/dtau from the regularised field (exterior_field.json, independent regularisation), r <= 3M;
  - minimum of f_r* (parabola through the three lowest points) and the horizon value (linear extrapolation to r = 2M);
  - share of the monopole in f_t (cancellation near the horizon);
  - Barack-Burko closure of the series emulated on our modes: sum to l = 17 plus 17^2 f^17 psi1(18) (their Eq. 12).
Usage: python3 exterior_F2.py  ->  exterior_F2.json, and ext_modes_at_eval.npz (regularised modes at R_EVAL, 1 MB)
Quick path without the run files:  EXT_MODES=ext_modes_at_eval.npz python3 exterior_F2.py
"""
import os, json
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import polygamma
import plunge as P
from modes import Kin
from exterior_analysis import regularised_modes, to_bb, R_EVAL
from bb_digitized import R as R_BB, FT, FR, F_EH

LSTAR = (12, 14, 16)
HS = ("0.003125", "0.00625", "0.0125")

EXT_MODES = os.environ.get("EXT_MODES", "")


if __name__ == "__main__":
    if EXT_MODES:
        z = np.load(EXT_MODES)
        assert np.allclose(z["R"], R_EVAL)
        tr = P.FallFromRest(float(z["r0"]))
        eta = tr.eta_of_r(R_EVAL); kin = Kin(tr, eta)
        RM = {h: z["reg_" + h] for h in HS}
    else:
        tr = P.FallFromRest(float(np.load("ext_h0.00625_L25.npz")["r0"]))
        eta = tr.eta_of_r(R_EVAL); kin = Kin(tr, eta)
        RM = {h: regularised_modes(f"ext_h{h}_L25.npz", tr, eta, kin, 25)[0] for h in HS}
        np.savez_compressed("ext_modes_at_eval.npz", r0=tr.r0, R=R_EVAL, **{"reg_" + h: RM[h] for h in HS})
    rich = lambda a, b: RM[a] + (RM[a] - RM[b]) / 3.0
    sets = {"best": rich("0.003125", "0.00625"), "prev": rich("0.00625", "0.0125"), "fine": RM["0.003125"]}
    Pu, Pe = kin.F2()
    F2 = -Pu[None, :] * kin.u_cov + Pe[None, :] * kin.e_cov
    l = np.arange(26); W = (2 * l - 1) * (2 * l + 3)
    S = {}
    for k, reg in sets.items():
        y = reg - F2[:, None, :] / W[None, :, None]
        Sa = np.cumsum(y, axis=1)                                          # (2, L+1, n), components (a, b)
        ft = np.array([to_bb(kin, Sa[0, L], Sa[1, L])[0] for L in range(26)])
        fr = np.array([to_bb(kin, Sa[0, L], Sa[1, L])[1] for L in range(26)])
        uf = kin.u_con[0][None, :] * Sa[0] + kin.u_con[1][None, :] * Sa[1]
        ef = kin.e_con[0][None, :] * Sa[0] + kin.e_con[1][None, :] * Sa[1]
        S[k] = dict(ft=ft, fr=fr, uf=uf, ef=ef)
    old = {round(p["r"], 4): p for p in json.load(open("exterior_results.json"))["points"]}
    out = []
    mid = LSTAR[1]
    print(f"{'r':>6} {'f_t':>10} {'err':>7} {'f_r*':>10} {'err':>7} | {'old f_t':>8} {'old f_r*':>8} | {'BB f_t':>7} {'BB f_r*':>7}")
    for k, r in enumerate(R_EVAL):
        rec = dict(r=float(r))
        for q in ("ft", "fr", "uf", "ef"):
            v = S["best"][q][mid, k]
            spread = 0.5 * np.ptp([S["best"][q][L, k] for L in LSTAR])
            grid = max(abs(S["prev"][q][mid, k] - v), abs(S["fine"][q][mid, k] - v))
            rec[q] = float(v); rec[q + "_err"] = float(np.hypot(spread, grid))
            rec[q + "_partial"] = [float(S["best"][q][L, k]) for L in range(6, 26)]
            rec[q + "_partial_prev"] = [float(S["prev"][q][L, k]) for L in range(6, 26)]
        j = np.where(np.isclose(R_BB, r))[0]
        rec["bb_ft"] = float(FT[j[0]]) if j.size else None
        rec["bb_fr"] = float(FR[j[0]]) if j.size else None
        o = old[round(float(r), 4)]
        rec["old_ft"], rec["old_ft_err"], rec["old_fr"], rec["old_fr_err"] = o["ft"], o["ft_err"], o["fr"], o["fr_err"]
        out.append(rec)
        bb = f"{rec['bb_ft']*1e4:+7.3f} {rec['bb_fr']*1e4:+7.3f}" if j.size else ""
        print(f"{r:6.3f} {rec['ft']*1e4:+10.4f} {rec['ft_err']*1e4:7.4f} {rec['fr']*1e4:+10.4f} {rec['fr_err']*1e4:7.4f} | "
              f"{o['ft']*1e4:+8.3f} {o['fr']*1e4:+8.3f} | {bb}")
    extra = {}
    # (1) u.f against the derivative of the regularised field (exterior_field.json: q = 1, l <= 60, full runs)
    if os.path.exists("exterior_field.json"):
        F = json.load(open("exterior_field.json"))["points"]
        tf = np.array([x["tau"] for x in F]); pf = np.array([x["PhiR"] for x in F]); rf = np.array([x["r"] for x in F])
        o = np.argsort(tf); tf, pf, rf = tf[o], pf[o], rf[o]
        cs = CubicSpline(tf, pf)
        def dloc(t0, deg, n):
            idx = np.argsort(abs(tf - t0))[:n]
            return np.polyfit(tf[idx] - t0, pf[idx], deg)[-2]
        print("\n u.f (modes, F[2] subtracted) against q dPhi^R/dtau (field), r <= 3M")
        for rec in out:
            if rec["r"] > 3.0 + 1e-9:
                continue
            t0 = float(np.interp(-rec["r"], -rf, tf))
            ds = np.array([cs(t0, 1), dloc(t0, 3, 6), dloc(t0, 2, 4)])
            rec["uf_field"] = float(ds[0]); rec["uf_field_err"] = float(0.5 * np.ptp(ds))
            ratio = rec["uf"] / ds[0]
            rerr = abs(ratio) * np.hypot(rec["uf_err"] / rec["uf"], rec["uf_field_err"] / ds[0])
            rec["uf_ratio"], rec["uf_ratio_err"] = float(ratio), float(rerr)
            print(f"  r={rec['r']:6.3f}  modes {rec['uf']:+.5e} +- {rec['uf_err']:.1e}   field {ds[0]:+.5e} +- {rec['uf_field_err']:.1e}"
                  f"   ratio {ratio:.4f} +- {rerr:.4f}")
    # (2) minimum of f_r* and horizon value
    rr = np.array([x["r"] for x in out]); fr = np.array([x["fr"] for x in out]); ft = np.array([x["ft"] for x in out])
    k = int(np.argmin(fr)); sel = [k - 1, k, k + 1]
    c = np.polyfit(rr[sel], fr[sel], 2); rmin = -c[1] / (2 * c[0]); fmin = np.polyval(c, rmin)
    i1, i2 = int(np.argmin(abs(rr - 2.01))), int(np.argmin(abs(rr - 2.005)))
    hor = lambda y: y[i2] + (y[i2] - y[i1]) * (2.005 - 2.0) / (2.01 - 2.005)
    extra["fr_min"] = dict(r=float(rmin), value=float(fmin), points=[float(rr[j]) for j in sel])
    extra["horizon"] = dict(ft=float(hor(ft)), fr=float(hor(fr)), err=float(max(out[i2]["ft_err"], out[i2]["fr_err"])))
    print(f"\n minimum of f_r*: {fmin*1e4:+.4f}e-4 at r = {rmin:.3f}M (parabola through r = {rr[sel]})")
    print(f" horizon (linear extrapolation from r = 2.01, 2.005): f_t = {hor(ft)*1e4:.4f}e-4, f_r* = {hor(fr)*1e4:.4f}e-4"
          f"  (BB Fig. 4B: about {F_EH[0]*1e4:.1f}e-4)")
    # (3) monopole share of f_t (best pair), and (4) Barack-Burko closure emulated on our modes
    a0 = sets["best"][:, 0, :]
    ft0 = np.array([to_bb(kin, a0[0], a0[1])[0]])[0]
    tail = 17**2 * polygamma(1, 18)
    print("\n monopole contribution to f_t, and Barack-Burko closure (sum to l = 17 + 17^2 f^17 psi1(18)) on our modes")
    for j, rec in enumerate(out):
        rec["ft_l0"] = float(ft0[j])
        emu = {}
        for lab, reg in (("best", sets["best"]), ("fine", RM["0.003125"])):
            Sx = reg[:, :18, j].sum(axis=1) + tail * reg[:, 17, j]
            fU, fv = -Sx[0], -Sx[1]; fu = (kin.a[j] - 4.0) / 4.0 * fU
            emu[lab] = (float(fu + fv), float(fv - fu))
        rec["bbrecipe"] = emu
        print(f"  r={rec['r']:6.3f}  l=0 share of f_t: {ft0[j]*1e4:+10.3f}e-4 (total {rec['ft']*1e4:+.4f})   "
              f"BB closure, best: ({emu['best'][0]*1e4:+.4f}, {emu['best'][1]*1e4:+.4f})  finest h: "
              f"({emu['fine'][0]*1e4:+.4f}, {emu['fine'][1]*1e4:+.4f})")
    json.dump(dict(points=out, LSTAR=LSTAR, hs=HS, bb_horizon=F_EH, **extra), open("exterior_F2.json", "w"), indent=1)
