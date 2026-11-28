r"""
Regularised field Phi^R outside the horizon (and across it, down to r = 1.2 M), from the full-history runs
(l <= 60, h = 0.0125 and 0.00625, Richardson).  Same regularisation as inside: subtract q per mode and the
zero-sum term d1 B1 with d1 = (1 - E^2)/8 - 1/(2r); plain partial sums to L* = 15, 20, 25 (spread = error,
with the Richardson correction added in quadrature).  Together with interior_results.json this gives the
dynamical mass m = m0 - q Phi^R along the whole plunge.
Usage: python3 exterior_field.py  ->  exterior_field.json
"""
import json
import numpy as np
import plunge as P
from modes import Kin, smoothed_gradients, families
from interior_analysis import FULL, L1, rich

LSTAR = (15, 20, 25)          # high-l modes of the full runs are not resolved near the horizon (plateaus.json)
R_EVAL = np.array([30.0, 25.0, 20.0, 15.0, 12.0, 10.0, 8.0, 7.0, 6.0, 5.0, 4.5, 4.0, 3.6, 3.3, 3.0, 2.7, 2.5,
                   2.3, 2.2, 2.1, 2.05, 2.02, 2.01, 2.005, 1.99, 1.9, 1.7, 1.5, 1.2])

if __name__ == "__main__":
    tr = P.FallFromRest(float(np.load(FULL[0.00625])["r0"]))
    eta = tr.eta_of_r(R_EVAL); kin = Kin(tr, eta)
    ps = {h: smoothed_gradients(dict(np.load(f)), tr, eta, lmax=L1)["psi"] for h, f in FULL.items()}
    best = rich(ps[0.00625], ps[0.0125], 2.0)
    Bf = families(L1, nk=1)
    out = []
    for k, r in enumerate(R_EVAL):
        d1 = (1 - tr.E**2) / 8 - 1 / (2 * r)
        vals = []
        for src in (best[:, k], ps[0.00625][:, k]):
            y = src - 1.0 - d1 * Bf[:, 0]
            S = np.cumsum(y)
            vals.append([S[Ls] / r for Ls in LSTAR])
        vals = np.array(vals)
        v = vals[0, 1]
        err = float(np.hypot(0.5 * np.ptp(vals[0]), abs(vals[1, 1] - v)))
        out.append(dict(r=float(r), tau=float(np.atleast_1d(tr.tau(eta[k]))[0]), tau_s=float(kin.tau_s[k]), PhiR=float(v), err=err))
        print(f"r={r:<6g} tau={out[-1]['tau']:8.3f} tau_s={kin.tau_s[k]:9.4f}  Phi^R = {v:+.6e} +- {err:.1e}", flush=True)
    json.dump(dict(points=out, E=tr.E, r0=tr.r0), open("exterior_field.json", "w"), indent=1)
