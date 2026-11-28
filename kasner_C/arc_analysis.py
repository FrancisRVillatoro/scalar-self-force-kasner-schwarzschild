r"""
Analysis of C on the vacuum Kasner circle (arc u in [1, inf), BKL parametrisation).

Prints and stores (arc_results.json):
  * the table along the arc: Rb value, Ra and Rc values where available, pole remainder of Rb,
    arc angle psi from the Schwarzschild point, angle chi = 60 deg - psi from the Milne point,
    Kretschmann invariant K T^4 = -16 p1 p2 p3, and an error estimate for Rb:
        err = |Rb - Rref| + |pole remainder of the finer of Rb and Rref|,
    with Rref = Rc (finer, all parameters refined) where available, otherwise Ra (coarser:
    the difference then over-estimates the error of Rb, see the validation table);
  * the sign check C + err < 0;
  * the local behaviour near u = 1 (C even in ln u) and near Milne (local exponents of |C| with
    respect to u, chi and K T^4);
  * empirical fits of C as a function of K T^4 (on the circle K T^4 fixes the point up to permutation);
  * the zero curve of C next to the circle from the off-circle points
        p = c + s (p_vac(u) - c),  c = (1/3, 1/3, 1/3),  sum p^2 - 1 = (2/3)(s^2 - 1):
    quadratic interpolation in x = sum p^2 - 1 through x = 0 (on-circle value) and the two
    off-circle values, all at resolution Ra; then the root is shifted by the Rb - Ra offset at x = 0.
    lambda = dC/dx at x = 0.  The point on the Schwarzschild ray comes from the axisymmetric scan.
  * the infrared shift RaIR - Ra (kappa_min = 1e-8 instead of 1e-6) at a few arc points (arc_scan_ir.json);
  * interior points s < 1 on the ray psi = 30 deg (disk_check.json), compared with the axisymmetric rays
    psi = 0 (Schwarzschild ray, p1 = 1/3 - 2s/3) and psi = 60 deg (Milne ray, p1 = 1/3 + 2s/3)
    interpolated from the axisymmetric scan (family_results.json, previous step).
Input files (all in the current directory; each one after arc_scan.json is optional):
    arc_scan.json, arc_scan_ir.json, arc_offcircle.json, family_results.json, disk_check.json
Usage: python3 arc_analysis.py
"""
import os
import sys, json
import numpy as np

CENTER = np.full(3, 1 / 3)
S_POINT = np.array([-1 / 3, 2 / 3, 2 / 3])
nan = float("nan")

def arc_angle(p):
    v = np.asarray(p) - CENTER; s = S_POINT - CENTER
    return float(np.degrees(np.arccos(np.clip(v @ s / np.sqrt((v @ v) * (s @ s)), -1, 1))))

def grouped(raw):
    rows = {}
    for r in raw.values():
        rows.setdefault(round(r["u"], 6), {})[r["res"]] = r
    return rows

def table(rows):
    out = []
    for u in sorted(rows):
        d = rows[u]
        if "Rb" not in d:
            continue
        b = d["Rb"]; p = np.array(b["p"])
        e = dict(u=u, p=p.tolist(), psi=arc_angle(p), KT4=float(-16 * np.prod(p)),
                 C=b["C"], rem=b["remainder"], g=b["g_range"], steps=b["max_steps"], failed=b["failed"],
                 C_Ra=d["Ra"]["C"] if "Ra" in d else nan, rem_Ra=d["Ra"]["remainder"] if "Ra" in d else nan,
                 C_Rc=d["Rc"]["C"] if "Rc" in d else nan, rem_Rc=d["Rc"]["remainder"] if "Rc" in d else nan)
        e["chi"] = 60.0 - e["psi"]
        # error of Rb: difference with the reference resolution plus the whole pole remainder of the
        # finer of the two (Rc is finer than Rb, Ra is coarser)
        if np.isfinite(e["C_Rc"]):
            e["ref"] = "Rc"; e["err"] = abs(e["C_Rc"] - e["C"]) + abs(e["rem_Rc"])
        else:
            e["ref"] = "Ra"; e["err"] = abs(e["C_Ra"] - e["C"]) + abs(e["rem"])
        out.append(e)
    return out

def zeros_from_offcircle(rows, off):
    by_u = {}
    for r in off.values():
        by_u.setdefault(round(r["u"], 6), []).append(r)
    zs = []
    for u in sorted(by_u):
        pts = sorted(by_u[u], key=lambda r: r["s"])
        res = pts[0]["res"]
        if u not in rows or res not in rows[u] or "Rb" not in rows[u] or len(pts) < 2:
            continue
        on = rows[u][res]
        x = np.array([0.0] + [float(np.dot(r["p"], r["p"]) - 1) for r in pts])
        y = np.array([on["C"]] + [r["C"] for r in pts])
        c2, c1, c0 = np.polyfit(x, y, 2)
        def root(cc0):
            rr = np.roots([c2, c1, cc0]); rr = rr[np.isreal(rr)].real
            x_lin = -cc0 / c1
            return float(rr[np.argmin(abs(rr - x_lin))])
        x_star = root(c0)
        shift = rows[u]["Rb"]["C"] - on["C"]
        x_corr = root(c0 + shift)
        s_of = lambda xx: float(np.sqrt(1 + 1.5 * xx))
        zs.append(dict(u=u, psi=arc_angle(on["p"]), res=res, s_star_res=s_of(x_star), s_star=s_of(x_corr),
                       ds=abs(s_of(x_corr) - s_of(x_star)), lam=float(c1), curv=float(c2),
                       C_vac=rows[u]["Rb"]["C"], first_order=1 + 3 * abs(rows[u]["Rb"]["C"]) / (4 * float(c1)),
                       x=x.tolist(), C=y.tolist()))
    return zs

def load(name):
    return json.load(open(name)) if os.path.exists(name) else None

if __name__ == "__main__":
    rows = grouped(load("arc_scan.json"))
    off, fam, disk, ir = load("arc_offcircle.json"), load("family_results.json"), load("disk_check.json"), load("arc_scan_ir.json")
    tab = table(rows)
    print(f"{'u':>6} {'p1':>9} {'p2':>9} {'p3':>9} {'psi':>7} {'chi':>7} {'K T^4':>7} {'C (Rb)':>15}"
          f" {'Rb-Ra':>9} {'Rc-Rb':>9} {'rem(Rb)':>9} {'err':>8} ref")
    for e in tab:
        p = e["p"]
        print(f"{e['u']:6.2f} {p[0]:+9.6f} {p[1]:+9.6f} {p[2]:+9.6f} {e['psi']:7.3f} {e['chi']:7.3f} {e['KT4']:7.4f}"
              f" {e['C']:+15.10f} {e['C']-e['C_Ra']:+9.1e} {e['C_Rc']-e['C']:+9.1e} {e['rem']:+9.1e} {e['err']:8.1e} {e['ref']}")
    print("\nRa and Rc pole remainders:", ", ".join(f"u={e['u']:.0f}: {e['rem_Ra']:+.1e} / {e['rem_Rc']:+.1e}"
                                                    for e in tab if np.isfinite(e["C_Rc"])))
    neg = all(e["C"] + e["err"] < 0 for e in tab)
    worst = max(tab, key=lambda e: e["err"] / abs(e["C"]))
    print(f"C + err < 0 at every arc point: {neg}   (largest err/|C| = {worst['err']/abs(worst['C']):.2e} at u = {worst['u']})")
    fits = {}
    near = [e for e in tab if e["u"] <= 1.3]
    x = np.array([np.log(e["u"])**2 for e in near]); y = np.array([e["C"] for e in near])
    if x.size >= 3:
        co = np.polyfit(x, y, 2)
        fits["near_u1"] = dict(C0=co[2], a2=co[1], a4=co[0])
        print(f"near u = 1: C ~ {co[2]:+.10f} + {co[1]:+.6e} (ln u)^2 + {co[0]:+.3e} (ln u)^4")
    far = [e for e in tab if e["u"] >= 3]
    if len(far) >= 2:
        lc = np.log([abs(e["C"]) for e in far])
        for name, var in (("u", [e["u"] for e in far]), ("chi", [e["chi"] for e in far]), ("K T^4", [e["KT4"] for e in far])):
            lv = np.log(var)
            sl = [(lc[i + 1] - lc[i]) / (lv[i + 1] - lv[i]) for i in range(len(far) - 1)]
            fits[f"slopes_{name}"] = sl
            print(f"local exponents d ln|C| / d ln {name:6s}:",
                  ", ".join(f"{far[i]['u']:.0f}-{far[i+1]['u']:.0f}: {sl[i]:+.3f}" for i in range(len(far) - 1)))
    K = np.array([e["KT4"] for e in tab]); C = np.array([e["C"] for e in tab])
    r = C / K**2
    print("C/(K T^4)^2:", ", ".join(f"{e['u']:.2f}: {ri:+.4e}" for e, ri in zip(tab, r)))
    A = np.vstack([K**2, K**3]).T
    co, *_ = np.linalg.lstsq(A / np.abs(C)[:, None], C / np.abs(C), rcond=None)
    relres = (A @ co - C) / np.abs(C)
    fits["K2K3"] = dict(c0=co[0], c1=co[1], max_rel_res=float(np.max(np.abs(relres))))
    print(f"fit C = (K T^4)^2 [c0 + c1 K T^4] (relative least squares): c0 = {co[0]:+.4e}, c1 = {co[1]:+.4e},"
          f" max relative residual {np.max(np.abs(relres)):.1e}")
    print("   residuals:", ", ".join(f"{e['u']:.2f}: {v:+.1e}" for e, v in zip(tab, relres)))
    # is there a term linear in K T^4?  free linear coefficient c_K in two fits
    for label, sel, cols in (("all points, C = cK K + c0 K^2 + c1 K^3 + c2 K^4", K > 0, (1, 2, 3, 4)),
                             ("K T^4 < 1.1 (u >= 3), C = cK K + c0 K^2 + c1 K^3", K < 1.1, (1, 2, 3))):
        A = np.vstack([K[sel]**j for j in cols]).T
        w = 1 / np.abs(C[sel])
        co3, *_ = np.linalg.lstsq(A * w[:, None], C[sel] * w, rcond=None)
        rr = (A @ co3 - C[sel]) * w
        fits[label] = dict(coef=co3.tolist(), max_rel_res=float(np.max(np.abs(rr))))
        print(f"fit {label}: cK = {co3[0]:+.2e} (cK/c0 = {co3[0]/co3[1]:+.1e}), c0 = {co3[1]:+.4e},"
              f" max rel. residual {np.max(np.abs(rr)):.1e}")
    # error-weighted version of the u >= 3 fit: standard deviation of cK from the error estimates
    sel = K < 1.1
    A = np.vstack([K[sel]**j for j in (1, 2, 3)]).T
    sig = np.array([e["err"] for e in tab])[sel]
    Aw = A / sig[:, None]
    cov = np.linalg.inv(Aw.T @ Aw)
    cw = cov @ (Aw.T @ (C[sel] / sig))
    chi2 = float(np.sum(((A @ cw - C[sel]) / sig)**2))
    fits["cK_weighted"] = dict(cK=float(cw[0]), sigma_cK=float(np.sqrt(cov[0, 0])), c0=float(cw[1]), chi2=chi2,
                               dof=int(sel.sum() - 3))
    print(f"error-weighted fit (u >= 3): cK = {cw[0]:+.2e} +- {np.sqrt(cov[0,0]):.1e}, c0 = {cw[1]:+.4e},"
          f" chi2 = {chi2:.2f} for {sel.sum() - 3} dof")
    res = dict(arc=tab, fits=fits)
    if ir is not None:
        print("\ninfrared check (same angular grid as Ra, kappa_min = 1e-8 instead of 1e-6):")
        irl = []
        for r in sorted(ir.values(), key=lambda r: r["u"]):
            u = round(r["u"], 6)
            dC = r["C"] - rows[u]["Ra"]["C"]
            print(f"  u={u:.2f}: C(RaIR) - C(Ra) = {dC:+.2e}")
            irl.append(dict(u=u, dC=dC))
        res["ir"] = irl
    if off is not None:
        print("\noff-circle points  p = c + s (p_vac(u) - c):")
        offl = []
        for o in sorted(off.values(), key=lambda o: (o["u"], o["s"])):
            p = np.array(o["p"]); sp2 = float(p @ p)
            print(f"  u={o['u']:.2f} s={o['s']:.4f}  sum p^2-1={sp2-1:+.6f}  C={o['C']:+.10f}  [{o['res']}]")
            offl.append(dict(u=o["u"], s=o["s"], C=o["C"], sum_p2_minus_1=sp2 - 1, res=o["res"]))
        res["offcircle"] = offl
        zs = zeros_from_offcircle(rows, off)
        if fam is not None:
            p1s = fam["zero_crossing"]["3"]
            zs.insert(0, dict(u=1.0, psi=0.0, res="axisymmetric", s_star=(1 / 3 - p1s) / (2 / 3), ds=1.5e-7,
                              lam=fam["slope_at_zero"] / (3 * (-1 / 3) - 1), C_vac=tab[0]["C"]))
        print("\nzero curve of C next to the circle (s* > 1: outside, sum p^2 > 1):")
        for z in zs:
            fo = 1 + 3 * abs(z["C_vac"]) / (4 * z["lam"])
            print(f"  u={z['u']:.2f} psi={z['psi']:6.3f}: s*-1 = {z['s_star']-1:.6e} (+-{z['ds']:.0e}),"
                  f" lambda = {z['lam']:.4f}, first order 3|C|/(4 lambda) = {fo-1:.6e}")
        res["zeros"] = zs
    if disk is not None and fam is not None:
        from scipy.interpolate import CubicSpline
        tb = sorted(fam["table"], key=lambda r: r["p1"])
        spl = CubicSpline([r["p1"] for r in tb], [r["C"] for r in tb])
        print("\ninterior of the disk (s < 1): C on three rays from the isotropic point")
        print(f"{'s':>5} {'sum p^2':>8} {'psi=0 (S ray)':>14} {'psi=30':>14} {'psi=60 (M ray)':>15}")
        dl = []
        for o in sorted(disk.values(), key=lambda o: o["s"]):
            s_ = o["s"]
            c0 = float(spl(1 / 3 - 2 * s_ / 3)); c60 = float(spl(1 / 3 + 2 * s_ / 3))
            print(f"{s_:5.2f} {1/3 + 2*s_**2/3:8.4f} {c0:+14.8f} {o['C']:+14.8f} {c60:+15.8f}")
            dl.append(dict(s=s_, psi=arc_angle(o["p"]), p=o["p"], C30=o["C"], C0=c0, C60=c60, res=o["res"]))
        res["disk"] = dl
    json.dump(res, open("arc_results.json", "w"), indent=1)
