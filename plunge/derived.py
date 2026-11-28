r"""
Quantities derived from interior_results.json:
  * primary estimate per radius (the full history F60 + F640 when present, otherwise full-only or hybrid,
    whichever has the smaller total error);
  * y = tau_s Phi^R / C versus x = ln tau_s: fit y = c0 + c1 tau_s^{2/3} + c2 tau_s^{4/3} on r <= R_FIT,
    weighted by the errors; c0 is the extrapolated coefficient (Kasner predicts c0 = 1);
  * u.f from the field: q dPhi^R/dtau = C (y - dy/dx) / tau_s^2 with dy/dx from a weighted smoothing
    spline of y(x); compared with the mode-sum u.f;
  * reliability of the force mode sums: smallest radius where the relative error of u.f, e.f is < 10, 20%.
Usage: python3 derived.py  ->  derived.json   (reads interior_results_fitP.json, written with FORCE_METHOD=fit)
"""
import json
import os
import numpy as np
from scipy.interpolate import UnivariateSpline

R_FIT = 0.05


def best(p, i):
    q = p.get("full")                       # full history (F60 and D1): the default when present
    if q is not None and np.isfinite(q["val"][i]):
        return q["val"][i], q["err"][i], "full"
    cands = []
    for key, w in (("full_only", 1.0), ("hybrid", 1.0001)):      # ties go to the full-history estimate
        q = p.get(key)
        if q is not None and np.isfinite(q["val"][i]):
            cands.append((q["err"][i] * w, q["val"][i], key))
    cands.sort()
    return cands[0][1], cands[0][0], cands[0][2]


if __name__ == "__main__":
    res = json.load(open(os.environ.get("RESULTS", "interior_results_fitP.json")))
    C = res["C"]
    pts = res["points"]
    r = np.array([p["r"] for p in pts]); ts = np.array([p["tau_s"] for p in pts])
    phi = np.array([best(p, 0)[:2] for p in pts]); src = [best(p, 0)[2] for p in pts]
    uf = np.array([best(p, 1)[:2] for p in pts]); ef = np.array([best(p, 2)[:2] for p in pts])
    y = ts * phi[:, 0] / C; ey = ts * phi[:, 1] / abs(C)
    out = dict(r=r.tolist(), tau=ts.tolist(), y=y.tolist(), ey=ey.tolist(), src=src)
    # extrapolation of y to tau_s -> 0
    m = r <= R_FIT
    X = np.vstack([np.ones(m.sum()), ts[m]**(2 / 3), ts[m]**(4 / 3)]).T
    W = 1.0 / np.maximum(ey[m], 1e-12)
    coef, *_ = np.linalg.lstsq(X * W[:, None], y[m] * W, rcond=None)
    cov = np.linalg.inv((X * W[:, None]).T @ (X * W[:, None]))
    chi2 = float(((((X @ coef) - y[m]) * W)**2).sum())
    dof = max(1, m.sum() - 3)
    scale = max(1.0, np.sqrt(chi2 / dof))
    c0, ec0 = float(coef[0]), float(np.sqrt(cov[0, 0]) * scale)
    # two-term alternative for the systematic part of the extrapolation
    X2 = X[:, :2]
    coef2, *_ = np.linalg.lstsq(X2 * W[:, None], y[m] * W, rcond=None)
    # the per-point errors are dominated by grid and fit components that are correlated between neighbouring
    # radii (chi2/dof << 1), so the quoted error is not allowed to fall below the per-point error near r -> 0
    e_corr = float(np.median(ey[r <= 0.005]))
    out.update(fit_c=coef.tolist(), c0=c0, c0_err_stat=ec0, c0_two_term=float(coef2[0]),
               c0_err=float(max(np.hypot(ec0, coef2[0] - c0), e_corr)), c0_err_pointwise=e_corr,
               chi2_dof=chi2 / dof, R_FIT=R_FIT)
    tt = np.geomspace(ts[m].max(), ts.min() / 3, 100)
    out["fit_tau"] = tt.tolist()
    out["fit_PhiR_tau_over_C"] = (coef[0] + coef[1] * tt**(2 / 3) + coef[2] * tt**(4 / 3)).tolist()
    out["fit_label"] = (rf"ajuste $c_0+c_1\tau_s^{{2/3}}+c_2\tau_s^{{4/3}}$ ($r\leq{R_FIT:g}M$), "
                        rf"$c_0={c0:.4f}\pm{out['c0_err']:.4f}$")
    # u.f from the field: q dPhi^R/dtau = C (y - dy/dx)/tau_s^2, x = ln tau_s.  For r <= R_FIT the fitted
    # form is differentiated (y - dy/dx = c0 + c1 tau^{2/3}/3 - c2 tau^{4/3}/3); above, a weighted spline.
    o = np.argsort(np.log(ts))
    x = np.log(ts)[o]; yy = y[o]; ww = 1.0 / np.maximum(ey[o], 1e-6)
    spl = UnivariateSpline(x, yy, w=ww, k=4, s=len(x))
    dydx = spl.derivative()(np.log(ts))
    uf_field = spl(np.log(ts)) - dydx
    fitd = coef[0] + coef[1] * ts**(2 / 3) / 3 - coef[2] * ts**(4 / 3) / 3
    uf_field[m] = fitd[m]
    out["tau"] = ts.tolist()
    out["dPhi_tau2_over_C"] = uf_field.tolist()
    out["uf_modesum_tau2_over_C"] = (ts**2 * uf[:, 0] / C).tolist()
    out["uf_modesum_err_tau2_over_C"] = (ts**2 * uf[:, 1] / abs(C)).tolist()
    out["uf_modesum_relerr"] = (uf[:, 1] / np.abs(uf[:, 0])).tolist()
    out["ef"] = ef[:, 0].tolist(); out["ef_err"] = ef[:, 1].tolist()
    out["ef_relerr"] = (ef[:, 1] / np.abs(ef[:, 0])).tolist()
    # where the force mode sums are reliable (relative error below 10 and 20 percent)
    for tag, rel in (("uf", uf[:, 1] / np.abs(uf[:, 0])), ("ef", ef[:, 1] / np.abs(ef[:, 0]))):
        for lim in (0.1, 0.2):
            ok = rel < lim
            out[f"{tag}_rmin_{int(lim*100)}pct"] = float(r[ok].min()) if ok.any() else None
    json.dump(out, open(os.environ.get("DERIVED", "derived.json"), "w"), indent=1)
    print(f"tau_s Phi^R / C -> c0 = {c0:.5f} +- {out['c0_err']:.5f} (stat {ec0:.5f}, two-term {coef2[0]:.5f}),"
          f" chi2/dof = {chi2/dof:.2f}, fit on r <= {R_FIT}")
    print("u.f tau^2/C (field) vs (mode sum):")
    for k in range(0, len(ts), 3):
        print(f"  r={r[k]:.4e}  field {out['dPhi_tau2_over_C'][k]:+.4f}   modes {out['uf_modesum_tau2_over_C'][k]:+.4f}"
              f" +- {out['uf_modesum_err_tau2_over_C'][k]:.1e}")
    print("smallest r with relative error below 10% / 20%:  u.f", out["uf_rmin_10pct"], out["uf_rmin_20pct"],
          "  e.f", out["ef_rmin_10pct"], out["ef_rmin_20pct"])
