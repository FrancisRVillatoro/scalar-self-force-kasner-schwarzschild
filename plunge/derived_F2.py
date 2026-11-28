r"""
Force inside the horizon with the next regularisation parameter subtracted exactly (interior_results.json,
FORCE_METHOD=F2), compared with the fitted-coefficient variant (interior_results_fitP.json).
  * u.f: mode sum versus q dPhi^R/dtau from the field (derived.json);
  * e.f: sign change; power law |e.f| = K tau_s^s on r <= R_PL; extrapolation e.f tau_s^{5/3} = K0 + K1 tau_s^{2/3}
    on r <= R_FIT; drag coefficient kappa = e.f tau_s^2 / v, with v the speed of the charge relative to the
    observers at rest in the interior coordinates (t = const), gamma v = E / sqrt(2M/r - 1).
Usage: python3 derived_F2.py  ->  derived_F2.json
"""
import json
import numpy as np

R_PL = 0.01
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


def fit_lin(X, y, ey):
    W = 1.0 / ey
    coef, *_ = np.linalg.lstsq(X * W[:, None], y * W, rcond=None)
    cov = np.linalg.inv((X * W[:, None]).T @ (X * W[:, None]))
    chi2 = float(((((X @ coef) - y) * W)**2).sum()); dof = max(1, len(y) - X.shape[1])
    return coef, np.sqrt(np.diag(cov)) * max(1.0, np.sqrt(chi2 / dof)), chi2 / dof


if __name__ == "__main__":
    res = json.load(open("interior_results.json")); old = json.load(open("interior_results_fitP.json"))
    der = json.load(open("derived.json"))
    C = res["C"]; E = res["E"]
    pts = res["points"]
    r = np.array([p["r"] for p in pts]); ts = np.array([p["tau_s"] for p in pts])
    uf = np.array([best(p, 1)[:2] for p in pts]); ef = np.array([best(p, 2)[:2] for p in pts])
    srcf = [best(p, 1)[2] for p in pts]
    uf_old = np.array([best(p, 1)[:2] for p in old["points"]]); ef_old = np.array([best(p, 2)[:2] for p in old["points"]])
    out = dict(r=r.tolist(), tau=ts.tolist(), src=srcf)
    # u.f: mode sum against the derivative of the field
    y_modes = ts**2 * uf[:, 0] / C; e_modes = ts**2 * uf[:, 1] / abs(C)
    # q dPhi^R/dtau from the field: weighted spline of y = tau_s Phi^R / C in x = ln tau_s, as in derived.py, but
    # with the field at r = 2.005 and 1.99 (exterior_field.json) added so that r = 1.9 is not at the spline's end;
    # for r <= R_FIT the fitted form of derived.py is differentiated, as there.
    from scipy.interpolate import UnivariateSpline
    ext = json.load(open("exterior_field.json"))
    xe = [p for p in ext["points"] if p["r"] in (2.005, 1.99)]
    yv = np.array(der["y"]); ey = np.array(der["ey"])
    x_all = np.r_[np.log(ts), [np.log(p["tau_s"]) for p in xe]]
    y_all = np.r_[yv, [p["tau_s"] * p["PhiR"] / C for p in xe]]
    e_all = np.r_[ey, [p["tau_s"] * p["err"] / abs(C) for p in xe]]
    o = np.argsort(x_all)
    spl = UnivariateSpline(x_all[o], y_all[o], w=1.0 / np.maximum(e_all[o], 1e-6), k=4, s=len(o))
    y_field = spl(np.log(ts)) - spl.derivative()(np.log(ts))
    c = der["fit_c"]; mfit = r <= der["R_FIT"]
    y_field[mfit] = (c[0] + c[1] * ts**(2 / 3) / 3 - c[2] * ts**(4 / 3) / 3)[mfit]
    # uncertainty of the field derivative: spread between the spline and local quadratic and cubic fits of
    # Phi^R(ln tau_s) on five neighbouring radii (where the fitted form is used, r <= R_FIT, the same spread)
    phi = yv * C / ts
    e_field = np.zeros_like(y_field)
    for k in range(len(r)):
        lo, hi = max(0, k - 2), min(len(r), k + 3)
        if hi - lo < 5:
            lo, hi = (0, 5) if k < 2 else (len(r) - 5, len(r))
        vals = [y_field[k]]
        for deg in (2, 3):
            cf = np.polyfit(np.log(ts[lo:hi]), phi[lo:hi], deg)
            vals.append(-np.polyval(np.polyder(cf), np.log(ts[k])) / ts[k] * ts[k]**2 / C)
        e_field[k] = 0.5 * np.ptp(vals)
    dev = (y_modes - y_field) / np.hypot(e_modes, e_field)
    out.update(uf_tau2_over_C=y_modes.tolist(), uf_err_tau2_over_C=e_modes.tolist(), uf_field_tau2_over_C=y_field.tolist(),
               uf_field_err_tau2_over_C=e_field.tolist(),
               uf_dev_sigma=dev.tolist(), uf_relerr=(uf[:, 1] / np.abs(uf[:, 0])).tolist(),
               uf_relerr_old=(uf_old[:, 1] / np.abs(uf_old[:, 0])).tolist(),
               ef=ef[:, 0].tolist(), ef_err=ef[:, 1].tolist(), ef_relerr=(ef[:, 1] / np.abs(ef[:, 0])).tolist(),
               ef_relerr_old=(ef_old[:, 1] / np.abs(ef_old[:, 0])).tolist())
    print(f"u.f: max |modes - field| = {np.abs(dev).max():.2f} combined sigma (r={r[np.argmax(np.abs(dev))]:.3g});"
          f" max |modes - field| = {np.max(np.abs(y_modes - y_field)):.4f} in units of C/tau_s^2;"
          f" max relative error of the mode sum {np.max(uf[:, 1] / np.abs(uf[:, 0])):.3f}"
          f" (largest away from the zero of u.f: {np.max((uf[:, 1] / np.abs(uf[:, 0]))[np.abs(y_modes) > 0.3]):.3f})")
    # Kasner limit of u.f from the mode sum alone: tau^2 u.f / C = d0 + d1 tau^{2/3} + d2 tau^{4/3} on r <= R_FIT
    mu = r <= R_FIT
    dcf, dce, dchi = fit_lin(np.vstack([np.ones(mu.sum()), ts[mu]**(2 / 3), ts[mu]**(4 / 3)]).T, y_modes[mu], e_modes[mu])
    d2c, _, _ = fit_lin(np.vstack([np.ones(mu.sum()), ts[mu]**(2 / 3)]).T, y_modes[mu], e_modes[mu])
    d0_err = float(max(np.hypot(dce[0], d2c[0] - dcf[0]), np.median(e_modes[mu & (r <= 0.005)])))
    out.update(uf_d0=float(dcf[0]), uf_d0_err=d0_err, uf_d0_stat=float(dce[0]), uf_d0_two_term=float(d2c[0]), uf_fit=dcf.tolist(),
               uf_chi2=dchi)
    print(f"tau^2 u.f / C from the mode sum alone -> d0 = {dcf[0]:.4f} +- {d0_err:.4f} (stat {dce[0]:.4f}, two-term {d2c[0]:.4f},"
          f" chi2/dof {dchi:.2f}); from the field, c0 = {der['c0']:.4f} +- {der['c0_err']:.4f}")
    # e.f: sign change
    for i in range(len(r) - 1):
        if ef[i, 0] < 0 < ef[i + 1, 0]:
            f = ef[i, 0] / (ef[i, 0] - ef[i + 1, 0])
            out["ef_zero_r"] = float(np.exp(np.log(r[i]) + f * (np.log(r[i + 1]) - np.log(r[i]))))
            print(f"e.f changes sign between r = {r[i]:.4g} and {r[i+1]:.4g} (r ~ {out['ef_zero_r']:.3g})")
    # power law on r <= R_PL
    m = (r <= R_PL) & (ef[:, 0] > 0)
    s_coef, s_err, s_chi = fit_lin(np.vstack([np.ones(m.sum()), np.log(ts[m])]).T, np.log(ef[m, 0]), ef[m, 1] / ef[m, 0])
    out.update(ef_slope=float(s_coef[1]), ef_slope_err=float(s_err[1]), ef_slope_chi2=s_chi, R_PL=R_PL)
    print(f"|e.f| ~ tau_s^s on r <= {R_PL}: s = {s_coef[1]:.4f} +- {s_err[1]:.4f} (chi2/dof {s_chi:.2f}); residual-velocity estimate -5/3")
    # extrapolation of e.f tau^{5/3}
    m = (r <= R_FIT) & (ef[:, 0] > 0)
    K = ef[m, 0] * ts[m]**(5 / 3); eK = ef[m, 1] * ts[m]**(5 / 3)
    X = np.vstack([np.ones(m.sum()), ts[m]**(2 / 3)]).T
    kc, ke, kchi = fit_lin(X, K, eK)
    X3 = np.vstack([np.ones(m.sum()), ts[m]**(2 / 3), ts[m]**(4 / 3)]).T
    kc3, ke3, _ = fit_lin(X3, K, eK)
    floor = float(np.median(eK[r[m] <= 0.005]))
    K0_err = float(max(np.hypot(ke[0], kc3[0] - kc[0]), floor))
    out.update(K0=float(kc[0]), K0_err=K0_err, K0_err_stat=float(ke[0]), K0_three_term=float(kc3[0]), K1=float(kc[1]),
               K_chi2=kchi, R_FIT=R_FIT, K_tau=ts[m].tolist(), K_val=K.tolist(), K_err=eK.tolist())
    print(f"e.f tau_s^(5/3) -> K0 = {kc[0]:.4e} +- {K0_err:.1e} (stat {ke[0]:.1e}; three-term {kc3[0]:.4e}; chi2/dof {kchi:.2f})")
    # drag coefficient
    gv = E / np.sqrt(np.maximum(2.0 / r - 1.0, 1e-300)); v = gv / np.sqrt(1 + gv**2)
    kap = ef[:, 0] * ts**2 / v; ekap = ef[:, 1] * ts**2 / v
    mm = (r <= R_FIT) & (ef[:, 0] > 0)
    cc, ce, cchi = fit_lin(np.vstack([np.ones(mm.sum()), ts[mm]**(2 / 3)]).T, kap[mm], ekap[mm])
    kfloor = float(np.median(ekap[mm & (r <= 0.005)]))
    out.update(kappa=kap.tolist(), kappa_err=ekap.tolist(), kappa0=float(cc[0]), kappa0_err=float(max(ce[0], kfloor)),
               v=v.tolist())
    print(f"kappa = e.f tau_s^2 / v -> {cc[0]:.4e} +- {max(ce[0], kfloor):.1e}   (|C| = {abs(C):.4e})")
    json.dump(out, open("derived_F2.json", "w"), indent=1)
