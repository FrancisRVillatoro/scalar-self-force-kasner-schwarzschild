r"""
Grid convergence inside the horizon.
  full-history runs, h = 0.025, 0.0125, 0.00625 (l <= 25): observed order p = log2(|d1| / |d2|) of psi_l
  late start C (r = 1.9, switch 0.6), N = 5000, 6750, 9000 (l <= 400): observed order from three grids
  with step ratios 1.35 and 1.333 (solved for p).
Usage: python3 convergence.py  ->  convergence.json
"""
import json
import numpy as np
from scipy.optimize import brentq
import plunge as P
from modes import smoothed_gradients

R = np.array([1.0, 0.1, 0.01, 0.0012])
LF = (0, 5, 10, 15, 20, 25)
LC = (0, 25, 50, 100, 200, 300, 400)

if __name__ == "__main__":
    tr = P.FallFromRest(float(np.load("full_h0.00625_L25_rmin0.001.npz")["r0"]))
    eta = tr.eta_of_r(R)
    ps = {h: smoothed_gradients(dict(np.load(f"full_h{h}_L25_rmin0.001.npz")), tr, eta, lmax=25)["psi"]
          for h in ("0.025", "0.0125", "0.00625")}
    out = dict(full=[], late=[])
    for k, r in enumerate(R):
        d1 = np.abs(ps["0.025"][:, k] - ps["0.0125"][:, k]); d2 = np.abs(ps["0.0125"][:, k] - ps["0.00625"][:, k])
        rec = dict(r=float(r), l=list(LF), diff_fine=[float(d2[l]) for l in LF], order=[float(np.log2(d1[l] / d2[l])) for l in LF])
        out["full"].append(rec)
        print(f"full  r={r:<7g} |psi(0.0125)-psi(0.00625)|: " + " ".join(f"{v:.1e}" for v in rec["diff_fine"]) +
              "   order: " + " ".join(f"{v:.2f}" for v in rec["order"]), flush=True)
    Ns = (5000, 6750, 9000)
    pc = {N: smoothed_gradients(dict(np.load(f"int_rs1.9_sw0.6_L400_N{N}_rmin0.001.npz")), tr, eta, lmax=400)["psi"]
          for N in Ns}
    for k, r in enumerate(R):
        rec = dict(r=float(r), l=list(LC), diff_fine=[], order=[])
        for l in LC:
            a = pc[5000][l, k] - pc[6750][l, k]; b = pc[6750][l, k] - pc[9000][l, k]
            # e(N) = K N^-p:  a/b = (5000^-p - 6750^-p) / (6750^-p - 9000^-p)
            g = lambda p: (5000.0**-p - 6750.0**-p) / (6750.0**-p - 9000.0**-p) - a / b
            try:
                p = brentq(g, 0.2, 8.0) if a / b > 0 else np.nan
            except ValueError:
                p = np.nan
            rec["diff_fine"].append(float(abs(b))); rec["order"].append(float(p))
        out["late"].append(rec)
        print(f"lateC r={r:<7g} |psi(6750)-psi(9000)|: " + " ".join(f"{v:.1e}" for v in rec["diff_fine"]) +
              "   order: " + " ".join(f"{v:.2f}" for v in rec["order"]), flush=True)
    json.dump(out, open("convergence.json", "w"), indent=1)
