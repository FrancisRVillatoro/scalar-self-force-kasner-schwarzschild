r"""
C3: closure of the exterior mode sums near the horizon, for each component and grid of runs X.

At r = 2.005M (and r = 6M for reference), in the components (t, r*) of Barack and Burko (BB), units of
1e-4 q^2/M^2:
  S17      partial sum of the regularized modes f^l - B, l = 0..17
  f17      regularized mode l = 17
  R_BB     closure of BB [their Eq. (12)]: 17^2 psi_1(18) f17
  R_ours   remainder of our sum relative to S17: f(ours) - S17, with f(ours) the sum of
           f^l - B - F[2]/((2l-1)(2l+3)) up to L* = 14 for the same grid (sum of F[2] family over l >= 0 is 0)
  F2 line  analytic mode F[2]/((2l-1)(2l+3)) at l = 17, its exact tail sum over l >= 18, and the BB closure
           applied to it (17^2 psi_1(18) F[2]/(33*37))
Grids: h = M/80, M/160, M/320 and the Richardson combinations (M/160, M/80) and (M/320, M/160).
Usage: python3 exterior_closure17.py  ->  exterior_closure17.json (stdout: log)
"""
import json
import os
import sys
import numpy as np
from scipy.special import polygamma

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plunge"))
import plunge as P                                    # noqa: E402
from modes import Kin                                 # noqa: E402
from exterior_analysis import to_bb, R_EVAL           # noqa: E402

LSTAR = 14

if __name__ == "__main__":
    z = np.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plunge", "ext_modes_at_eval.npz"))
    assert np.allclose(z["R"], R_EVAL)
    tr = P.FallFromRest(float(z["r0"])); kin = Kin(tr, tr.eta_of_r(R_EVAL))
    RM = {h: z["reg_" + h] for h in ("0.0125", "0.00625", "0.003125")}
    sets = {"M/80": RM["0.0125"], "M/160": RM["0.00625"], "M/320": RM["0.003125"],
            "Rich M/160-M/80": RM["0.00625"] + (RM["0.00625"] - RM["0.0125"]) / 3.0,
            "Rich M/320-M/160": RM["0.003125"] + (RM["0.003125"] - RM["0.00625"]) / 3.0}
    Pu, Pe = kin.F2()
    F2 = -Pu[None, :] * kin.u_cov + Pe[None, :] * kin.e_cov                    # (2, n), covariant (a, b)
    l = np.arange(26); W = (2 * l - 1) * (2 * l + 3)
    tailfac = 17**2 * float(polygamma(1, 18))
    out = {}
    for rr in (2.005, 6.0):
        j = int(np.argmin(np.abs(R_EVAL - rr)))
        rec = {}
        F2t, F2r = (x[j] for x in to_bb(kin, F2[0], F2[1]))
        exact_tail = 0.25 * (1 / 35 + 1 / 37)                                  # sum_{l>=18} 1/((2l-1)(2l+3))
        rec["F2"] = dict(t=float(F2t), rs=float(F2r))
        rec["F2_mode17"] = dict(t=float(F2t / W[17]), rs=float(F2r / W[17]))
        rec["F2_tail_exact"] = dict(t=float(F2t * exact_tail), rs=float(F2r * exact_tail))
        rec["F2_tail_BB"] = dict(t=float(F2t / W[17] * tailfac), rs=float(F2r / W[17] * tailfac))
        for name, reg in sets.items():
            ft_l, fr_l = to_bb(kin, reg[0], reg[1])                             # (26, n) per mode, (t, r*)
            S17 = np.array([ft_l[:18, j].sum(), fr_l[:18, j].sum()])
            f17 = np.array([ft_l[17, j], fr_l[17, j]])
            RBB = tailfac * f17
            y = reg - F2[:, None, :] / W[None, :, None]
            ftF, frF = to_bb(kin, y[0, :LSTAR + 1].sum(axis=0), y[1, :LSTAR + 1].sum(axis=0))
            ours = np.array([ftF[j], frF[j]])
            rec[name] = dict(S17=S17.tolist(), f17=f17.tolist(), R_BB=RBB.tolist(), BB_total=(S17 + RBB).tolist(),
                             ours=ours.tolist(), R_ours=(ours - S17).tolist(),
                             partial=[[float(ft_l[:L + 1, j].sum()), float(fr_l[:L + 1, j].sum())] for L in range(26)])
        out[f"{rr:g}"] = rec
    # observed order of our sums at r = 2.005M and 2.01M, and the horizon value with extrapolations of order 2 and 1
    order = {}
    for rr in (2.005, 2.01):
        j = int(np.argmin(np.abs(R_EVAL - rr)))
        vals = {}
        for name in ("M/80", "M/160", "M/320"):
            reg = sets[name]
            y = reg - F2[:, None, :] / W[None, :, None]
            ftF, frF = to_bb(kin, y[0, :LSTAR + 1].sum(axis=0), y[1, :LSTAR + 1].sum(axis=0))
            vals[name] = np.array([ftF[j], frF[j]])
        d1, d2 = vals["M/80"] - vals["M/160"], vals["M/160"] - vals["M/320"]
        order[f"{rr:g}"] = dict(p=np.log2(np.abs(d1 / d2)).tolist(), rich2=(vals["M/320"] + (vals["M/320"] - vals["M/160"]) / 3).tolist(),
                                rich1=(2 * vals["M/320"] - vals["M/160"]).tolist(), grids={k: v.tolist() for k, v in vals.items()})
    hor = {}
    for kind in ("rich2", "rich1"):
        a, b = np.array(order["2.01"][kind]), np.array(order["2.005"][kind])
        hor[kind] = (b + (b - a) * (2.005 - 2.0) / (2.01 - 2.005)).tolist()
    json.dump(dict(radii=out, LSTAR=LSTAR, closure_factor=tailfac, order=order, horizon=hor),
              open("exterior_closure17.json", "w"), indent=1)
    for rr, o in order.items():
        print(f"r = {rr}M: our sums (t, r*) on M/80, M/160, M/320: " + ", ".join(f"({v[0]*1e4:.4f}, {v[1]*1e4:.4f})" for v in o["grids"].values())
              + f"; observed order ({o['p'][0]:.2f}, {o['p'][1]:.2f}); order 2: ({o['rich2'][0]*1e4:.4f}, {o['rich2'][1]*1e4:.4f});"
              f" order 1: ({o['rich1'][0]*1e4:.4f}, {o['rich1'][1]*1e4:.4f})")
    print(f"horizon (linear from 2.01, 2.005): order 2 ({hor['rich2'][0]*1e4:.4f}, {hor['rich2'][1]*1e4:.4f}),"
          f" order 1 ({hor['rich1'][0]*1e4:.4f}, {hor['rich1'][1]*1e4:.4f})")
    s = 1e4
    for rr, rec in out.items():
        print(f"r = {rr}M  (units 1e-4 q^2/M^2)  F[2]: t {rec['F2']['t']*s:.3f}, r* {rec['F2']['rs']*s:.3f};"
              f" F[2] mode 17: t {rec['F2_mode17']['t']*s:.4f}, r* {rec['F2_mode17']['rs']*s:.4f};"
              f" exact tail l>=18: t {rec['F2_tail_exact']['t']*s:.3f}, r* {rec['F2_tail_exact']['rs']*s:.3f};"
              f" BB closure of it: t {rec['F2_tail_BB']['t']*s:.3f}, r* {rec['F2_tail_BB']['rs']*s:.3f}")
        print(f"  {'grid':18s} | {'S17_t':>9} {'f17_t':>8} {'R_BB_t':>8} {'BB_t':>8} {'ours_t':>8} {'R_ours_t':>8} |"
              f" {'S17_r':>9} {'f17_r':>8} {'R_BB_r':>8} {'BB_r':>8} {'ours_r':>8} {'R_ours_r':>8}")
        for name in ("M/80", "M/160", "M/320", "Rich M/160-M/80", "Rich M/320-M/160"):
            v = rec[name]
            print(f"  {name:18s} | " + " ".join(f"{v[k][0]*s:8.3f}" for k in ("S17", "f17", "R_BB", "BB_total", "ours", "R_ours"))
                  + " | " + " ".join(f"{v[k][1]*s:8.3f}" for k in ("S17", "f17", "R_BB", "BB_total", "ours", "R_ours")))
