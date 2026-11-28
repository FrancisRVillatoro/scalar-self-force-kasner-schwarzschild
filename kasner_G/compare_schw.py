r"""
Comparison of the Kasner drag coefficient with the radial plunge in Schwarzschild.

Input: ../plunge/derived_F2.json (radial plunge, written by plunge/derived_F2.py),
       drag_baseline.json and drag_convergence.json (this folder).
In Schwarzschild, e.f = kappa v q^2 / tau_s^2 with e the unit normal to u in the (t, r) plane whose spatial
part points along +d_t, opposite to the residual motion; v is the speed relative to the t = const
observers.  kappa(tau) = e.f tau^2 / v was extrapolated with kappa0 + kappa1 tau^{2/3} on r <= 0.05M.
Here: the free fit is reproduced, the fit is repeated with kappa0 fixed to the Kasner value, and
K0 = lim e.f tau^{5/3} is compared through v / tau^{1/3} -> E (3/sqrt 2)^{1/3} / sqrt 2.
Writes compare_schw.json.
"""
import json
import os
import numpy as np

def wls(X, y, ey):
    W = 1 / ey**2
    A = X.T @ (W[:, None] * X); b = X.T @ (W * y)
    cov = np.linalg.inv(A); c = cov @ b
    chi2 = float(np.sum(W * (y - X @ c)**2)); dof = max(len(y) - X.shape[1], 1)
    return c, np.sqrt(np.diag(cov)), chi2 / dof

if __name__ == "__main__":
    d = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plunge",
                                    "derived_F2.json")))
    base = json.load(open("drag_baseline.json"))
    conv = json.load(open("drag_convergence.json"))
    kK = base["kappa_kasner"]
    kK_err = float(np.hypot(conv["_summary"]["max_abs_dev"], base["C_kasner_err"]))
    r = np.array(d["r"]); ts = np.array(d["tau"]); kap = np.array(d["kappa"]); ek = np.array(d["kappa_err"])
    ef = np.array(d["ef"])
    m = (r <= d["R_FIT"]) & (ef > 0)
    X = np.vstack([np.ones(m.sum()), ts[m]**(2 / 3)]).T
    c, e, chi = wls(X, kap[m], ek[m])
    floor = float(np.median(ek[m & (r <= 0.005)]))
    # constrained fit: kappa0 fixed to the Kasner value
    c1, e1, chi1 = wls(ts[m, None]**(2 / 3), kap[m] - kK, ek[m])
    # K0 through v / tau^{1/3}
    from scipy.optimize import brentq
    r0 = brentq(lambda x: x + 2 * np.log(x / 2 - 1) - 40.0, 2.0001, 100.0)   # fall from rest at r*_0 = 40M
    E = np.sqrt(1 - 2 / r0)
    vfac = E * (3 / np.sqrt(2))**(1 / 3) / np.sqrt(2)
    out = dict(kappa_kasner=kK, kappa_kasner_err=kK_err,
               kappa0_schw=float(c[0]), kappa0_schw_err=float(max(e[0], floor)), kappa0_schw_err_stat=float(e[0]),
               kappa1_schw=float(c[1]), chi2_free=chi, kappa1_constrained=float(c1[0]), kappa1_constrained_err=float(e1[0]),
               chi2_constrained=chi1, ratio=float(c[0] / kK), n_points=int(m.sum()), r_max=float(d["R_FIT"]),
               K0_kasner=float(kK * vfac), K0_schw=d["K0"], K0_schw_err=d["K0_err"], v_over_tau13=float(vfac),
               C_kasner=base["C_kasner"], G_kasner=base["G_kasner"])
    out["deviation_sigma_conservative"] = float((c[0] - kK) / out["kappa0_schw_err"])
    out["deviation_sigma_stat"] = float((c[0] - kK) / e[0])
    # innermost radii, point by point
    inner = np.argsort(r)[:6]
    out["inner_points"] = [dict(r=float(r[i]), tau=float(ts[i]), kappa=float(kap[i]), err=float(ek[i]),
                                pull=float((kap[i] - kK) / ek[i])) for i in sorted(inner, key=lambda i: -r[i])]
    json.dump(out, open("compare_schw.json", "w"), indent=1)
    print(f"Kasner:        kappa = {kK:.6e} +- {kK_err:.1e}   (G = {base['G_kasner']:+.6e}, C = {base['C_kasner']:+.6e})")
    print(f"Schwarzschild: kappa0 = {c[0]:.4e} +- {out['kappa0_schw_err']:.1e} (stat {e[0]:.1e}); "
          f"kappa1 = {c[1]:+.3e}; chi2/dof {chi:.3f}; {m.sum()} points r <= {d['R_FIT']}")
    print(f"ratio Schwarzschild / Kasner = {c[0]/kK:.4f};  deviation {out['deviation_sigma_conservative']:+.2f} sigma "
          f"(conservative), {out['deviation_sigma_stat']:+.2f} sigma (statistical)")
    print(f"kappa0 fixed to Kasner: kappa1 = {c1[0]:+.3e} +- {e1[0]:.1e}, chi2/dof {chi1:.3f} (free: {chi:.3f})")
    print(f"K0: Kasner {out['K0_kasner']:.4e}  vs Schwarzschild {d['K0']:.4e} +- {d['K0_err']:.1e}")
    for p in out["inner_points"]:
        print(f"   r = {p['r']:.4g}  kappa = {p['kappa']:.3e} +- {p['err']:.1e}   pull vs Kasner {p['pull']:+.2f}")
