r"""
History (memory) of the interior modes: full-history runs F (release from rest at r*_0 = 40M, l <= 60)
versus late-start runs (charge created inside the horizon at r_s with a smooth switch-on of proper
duration sw): E (1.99, 1.0), G (1.99, 0.8), C (1.9, 0.6), D (1.5, 0.4).

For each evaluation radius it prints, per l-block, max|psi_X - psi_Y| and the same for the regularised
force modes projected on u and on e, and the partial sums of the differences beyond l = L1.  These
numbers fix the error of the hybrid sum (l <= L1 from the full runs, l > L1 from a late start).
Usage: python3 history_check.py  ->  history_check.json
"""
import json
import numpy as np
import plunge as P
from modes import Kin
from interior_analysis import modes_at, rich

FULL = {0.0125: "full_h0.0125_L60_rmin0.001.npz", 0.00625: "full_h0.00625_L60_rmin0.001.npz"}
LATE = {"E": ("int_rs1.99_sw1_L400_N9000_rmin0.001.npz", "int_rs1.99_sw1_L400_N6750_rmin0.001.npz", 9000 / 6750),
        "G": ("int_rs1.99_sw0.8_L400_N9000_rmin0.001.npz", "int_rs1.99_sw0.8_L400_N6750_rmin0.001.npz", 9000 / 6750),
        "C": ("int_rs1.9_sw0.6_L400_N9000_rmin0.001.npz", "int_rs1.9_sw0.6_L400_N6750_rmin0.001.npz", 9000 / 6750),
        "D": ("int_rs1.5_sw0.4_L400_N8500_rmin0.001.npz", "int_rs1.5_sw0.4_L400_N6400_rmin0.001.npz", 8500 / 6400)}
L1, L = 60, 400
R_EVAL = np.array([1.5, 1.0, 0.5, 0.3, 0.1, 0.03, 0.01, 0.003, 0.0012])
BLOCKS = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 61), (61, 80), (80, 100), (100, 150),
          (150, 200), (200, 300), (300, 401)]

if __name__ == "__main__":
    d0 = dict(np.load(FULL[0.00625]))
    tr = P.FallFromRest(float(d0["r0"]))
    eta_e = tr.eta_of_r(R_EVAL)
    kin = Kin(tr, eta_e)
    pf, rf = {}, {}
    for h, f in FULL.items():
        pf[h], rf[h] = modes_at(f, tr, eta_e, kin, L1)
    psi = {"F": rich(pf[0.00625], pf[0.0125], 2.0)}
    reg = {"F": rich(rf[0.00625], rf[0.0125], 2.0)}
    for k, (ff, fc, ratio) in LATE.items():
        p1, r1 = modes_at(ff, tr, eta_e, kin, L)
        p2, r2 = modes_at(fc, tr, eta_e, kin, L)
        psi[k] = rich(p1, p2, ratio); reg[k] = rich(r1, r2, ratio)
        psi[k + "_res"] = np.abs(p1 - p2); reg[k + "_res"] = np.abs(r1 - r2)

    def proj(rg, kk, which):
        v = kin.u_con if which == "u" else kin.e_con
        return v[0, kk] * rg[0, :, kk] + v[1, kk] * rg[1, :, kk]

    out = []
    for kk, rr in enumerate(R_EVAL):
        ts = float(kin.tau_s[kk])
        rec = dict(r=float(rr), tau_s=ts, pairs={})
        print(f"\n=== r = {rr}  tau_s = {ts:.4e}  r/tau_s = {rr/ts:.2f}  (C/tau_s = {-1.0118e-3/ts:+.4e})")
        for X, Y in (("F", "E"), ("F", "G"), ("F", "C"), ("E", "G"), ("C", "D"), ("E", "C")):
            lm = L1 if "F" in (X, Y) else L
            dp = psi[X][:lm + 1, kk] - psi[Y][:lm + 1, kk]
            du = proj(reg[X], kk, "u")[:lm + 1] - proj(reg[Y], kk, "u")[:lm + 1]
            de = proj(reg[X], kk, "e")[:lm + 1] - proj(reg[Y], kk, "e")[:lm + 1]
            bl = [(a, min(b, lm + 1)) for a, b in BLOCKS if a <= lm]
            row = dict(blocks=bl,
                       psi=[float(np.abs(dp[a:b]).max()) for a, b in bl],
                       uf=[float(np.abs(du[a:b]).max()) for a, b in bl],
                       ef=[float(np.abs(de[a:b]).max()) for a, b in bl],
                       dpsi=dp.tolist(), duf=du.tolist(), def_=de.tolist())
            if lm == L:
                row["tail_psi_over_r"] = float(dp[L1 + 1:].sum() / rr)
                row["tail_uf"] = float(du[L1 + 1:].sum()); row["tail_ef"] = float(de[L1 + 1:].sum())
            rec["pairs"][X + Y] = row
            print(f"  {X}-{Y}: max|dpsi| " + " ".join(f"[{a},{b}):{v:.1e}" for (a, b), v in zip(bl, row["psi"])))
            print(f"        max|du.f| " + " ".join(f"{v:.1e}" for v in row["uf"]))
            print(f"        max|de.f| " + " ".join(f"{v:.1e}" for v in row["ef"]))
            if lm == L:
                print(f"        sums over l > {L1}: dPhi = {row['tail_psi_over_r']:+.3e}  du.f = {row['tail_uf']:+.3e}"
                      f"  de.f = {row['tail_ef']:+.3e}")
        for k in ("E", "G", "C", "D"):
            rp = psi[k + "_res"][:, kk]
            print(f"  resolution {k} (fine - coarse) max|dpsi|: " +
                  " ".join(f"{rp[a:b].max():.1e}" for a, b in BLOCKS))
        out.append(rec)
    json.dump(dict(points=out, L1=L1, L=L), open("history_check.json", "w"))
