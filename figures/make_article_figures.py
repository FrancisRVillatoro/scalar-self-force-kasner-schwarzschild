r"""
Figures of the article (one panel per PDF file, single-column width, Computer Modern fonts).
Data are read from the folders of the repository (each can be redirected with the environment variable shown):
  KASNER_C  = ../kasner_C          (C for the Schwarzschild exponents, the axisymmetric family, the vacuum circle)
  KASNER_K  = ../kasner_G          (first order in the velocity: G and kappa)
  PLUNGE    = ../plunge            (radial plunge in Schwarzschild)
and from ../analysis: history_runs_psum.json and history_fits.json (E = 1 histories), field_derivative.json,
realizations_all.json and sum_closures.json (systematic uncertainty of the limits), plateaus_interior.json
(plateau test inside the horizon) and overlap_checks.json (late starts against the full history), and from
  SWITCH_ON = ../kasner_switch_on   (switch-on test of the adiabatic definition in Kasner)
File names are fixed; do not rename them once the manuscript uses them.
"""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from scipy.interpolate import PchipInterpolator, CubicSpline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KC = os.environ.get("KASNER_C", os.path.join(ROOT, "kasner_C"))
KK = os.environ.get("KASNER_K", os.path.join(ROOT, "kasner_G"))
PL = os.environ.get("PLUNGE", os.path.join(ROOT, "plunge"))
D2 = os.environ.get("SWITCH_ON", os.path.join(ROOT, "kasner_switch_on"))
AN = os.path.join(ROOT, "analysis")
sys.path.insert(0, KC); sys.path.insert(0, PL)

INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
BLUES = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
MARK = ["o", "s", "^", "D", "v", "P", "X", "*"]
C_KASNER = -1.011797494e-3
W, H = 3.4, 2.45

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.7, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 1.2, "lines.markersize": 3.5})

OUT = os.path.dirname(os.path.abspath(__file__))


def save(fig, name):
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close(fig)


def jload(path):
    return json.load(open(path))


def eb(ax, x, y, e, **kw):
    """error bars without caps, white edge on markers."""
    kw.setdefault("ms", 3.5); kw.setdefault("mec", "white"); kw.setdefault("mew", 0.5)
    kw.setdefault("elinewidth", 0.7); kw.setdefault("capsize", 0)
    return ax.errorbar(x, y, yerr=e, **kw)


def logx_ticks(ax, ticks):
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(mt.NullFormatter())


# ----------------------------------------------------------------------------------------------- Kasner: C
def kasner_C_cumulative():
    from compute_C import composite_gl
    from family_scan import RES
    raw = jload(os.path.join(KC, "family_scan.json"))

    def cumulative(r, key="R2", cs=0.5):
        prm = RES[key]
        Wn, _ = composite_gl(0.0, 1.0, prm["nw_pan"], 8)
        Yn, _ = composite_gl(0.0, prm["ymax"], prm["ny_pan"], 8)
        I = np.array(r["Ic"]); n1 = Wn.size
        g1 = CubicSpline(Wn, cs * 4 * Wn**3 * I[:n1]).antiderivative()
        g2 = CubicSpline(Yn, (1 - cs) * np.exp(-Yn) * I[n1:]).antiderivative()
        wf = np.linspace(0, 1, 400); yf = np.linspace(0, prm["ymax"], 800)
        c = np.concatenate([cs * wf**4, 1 - (1 - cs) * np.exp(-yf)])
        cum = np.concatenate([g1(wf) - g1(0), g1(1) - g1(0) + g2(yf) - g2(0)]) / (2 * np.pi**2)
        return c, cum + np.where(c >= c[-1], r["remainder"], 0.0)

    fig, ax = plt.subplots(figsize=(W, H))
    ax.axhline(0, color=AXIS, lw=0.7)
    for i, (p1, lab) in enumerate([(-1 / 3, r"$p_1=-1/3$ (Schwarzschild)"), (1 / 3, r"$p_1=1/3$ (isotropic)"),
                                   (0.9, r"$p_1=0.9$")]):
        r = raw[f"{p1:.6f}_R2"]
        c, cum = cumulative(r)
        ax.plot(c, cum, color=SERIES[i], label=lab)
        ax.plot([1.0], [r["C"]], "o", color=SERIES[i], ms=3.5, mec="white", mew=0.5)
    ax.set_xlabel(r"$c=k_z/k$")
    ax.set_ylabel(r"$(2\pi^2)^{-1}\int_0^{c}I(c^\prime)\,dc^\prime$")
    ax.legend(loc="lower left")
    save(fig, "kasner_C_cumulative")


def kasner_C_family():
    res = jload(os.path.join(KC, "family_results.json")); tab = res["table"]
    p = np.array([e["p1"] for e in tab]); C = np.array([e["C"] for e in tab])
    phys = p >= -1 / 3 - 1e-9
    fig, ax = plt.subplots(figsize=(W, H))
    ax.axhline(0, color=AXIS, lw=0.7)
    ax.plot(p[phys], C[phys], "-o", color=SERIES[0], ms=3, lw=1.0, mec="white", mew=0.4,
            label=r"$\Sigma_ip_i^2\leq1$")
    ax.plot(p[~phys], C[~phys], "--o", color=SERIES[0], ms=3, lw=0.9, mfc="white",
            label=r"$\Sigma_ip_i^2>1$ (formal)")
    ax.plot([1.0], [0.0], "s", color=SERIES[0], ms=4)
    ax.plot([1 / 3], [res["C_iso_closed"]], "*", color=INK, ms=7, zorder=4)
    ax.annotate("isotropic, closed form", (1 / 3, res["C_iso_closed"]), xytext=(-0.85, -0.14), color=INK2,
                fontsize=6.5, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.annotate("Schwarzschild", (-1 / 3, -0.001), xytext=(-0.30, 0.06), color=INK2, fontsize=6.5,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.annotate("Milne", (1.0, 0.0), xytext=(0.80, 0.05), color=INK2, fontsize=6.5,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.set_xlabel(r"$p_1$")
    ax.set_ylabel(r"$C$")
    ax.legend(loc="upper right")
    save(fig, "kasner_C_family")

    sel = [e for e in tab if -0.41 <= e["p1"] <= -0.24]
    p = np.array([e["p1"] for e in sel]); C = np.array([e["C"] for e in sel])
    co = np.polyfit(p, C, 3)
    pp = np.linspace(-0.405, -0.245, 200)
    fig, ax = plt.subplots(figsize=(W, H))
    ax.axhline(0, color=AXIS, lw=0.7)
    ax.axvline(-1 / 3, color=MUTED, lw=0.7, ls=":")
    ax.plot(pp, np.polyval(co, pp) * 1e3, color=SERIES[0], lw=0.9)
    m = p >= -1 / 3 - 1e-9
    ax.plot(p[m], C[m] * 1e3, "o", color=SERIES[0], ms=3.5, mec="white", mew=0.4)
    ax.plot(p[~m], C[~m] * 1e3, "o", color=SERIES[0], ms=3.5, mfc="white")
    z = res["zero_crossing"]["3"]
    ax.plot([z], [0], "x", color=INK, ms=6, mew=1.2)
    ax.annotate(rf"$p_1^*={z:.7f}$", (z, 0), xytext=(-0.40, -12), color=INK2, fontsize=6.5,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.text(-1 / 3 + 0.003, 25, r"$p_1=-1/3$", color=INK2, fontsize=6.5)
    ax.set_xlabel(r"$p_1$")
    ax.set_ylabel(r"$10^3\,C$")
    save(fig, "kasner_C_family_zero")


def kasner_C_local_tail():
    res = jload(os.path.join(KC, "family_results.json")); tab = res["table"]
    p = np.array([e["p1"] for e in tab]); C = np.array([e["C"] for e in tab])
    phys = p >= -1 / 3 - 1e-9
    p, C = p[phys], C[phys]
    Cl = (3 * p + 1) * (p - 1) / 24
    fig, ax = plt.subplots(figsize=(W, H))
    ax.axhline(0, color=AXIS, lw=0.7)
    ax.plot(p, C, "-o", color=SERIES[0], ms=3, lw=1.0, mec="white", mew=0.4, label=r"$C$")
    ax.plot(p, Cl, "-", color=SERIES[1], lw=1.0, label=r"$C_{\rm loc}=(\Sigma_ip_i^2-1)/12$")
    ax.plot(p, C - Cl, "-s", color=SERIES[2], ms=3, lw=1.0, mec="white", mew=0.4, label=r"$C-C_{\rm loc}$")
    ax.set_xlabel(r"$p_1$")
    ax.set_ylabel(r"contribution to $C$")
    ax.set_ylim(-0.165, 0.045)
    ax.legend(loc="upper center", ncol=3, handlelength=1.5, columnspacing=1.0)
    save(fig, "kasner_C_local_tail")


def kasner_C_circle():
    res = jload(os.path.join(KC, "arc_results.json")); arc = res["arc"]
    psi = np.array([e["psi"] for e in arc]); C = np.array([e["C"] for e in arc])
    fig, ax = plt.subplots(figsize=(W, H))
    ax.axhline(0, color=AXIS, lw=0.7)
    pp = np.linspace(0, 60, 400)
    ax.plot(pp, PchipInterpolator(np.r_[psi, 60.0], np.r_[C, 0.0] * 1e3)(pp), "-", color=SERIES[0], lw=0.9)
    ax.plot(psi, C * 1e3, "o", color=SERIES[0], ms=3.5, mec="white", mew=0.5)
    ax.plot([60.0], [0.0], "s", color=SERIES[0], ms=4, mec="white", mew=0.5)
    ax.annotate(r"Schwarzschild $(-\frac{1}{3},\frac{2}{3},\frac{2}{3})$", (psi[0], C[0] * 1e3), xytext=(12, -0.98),
                color=INK2, fontsize=6.5, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.annotate(r"Milne $(0,0,1)$", (60, 0), xytext=(42, -0.3), color=INK2, fontsize=6.5,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.set_xlim(-2, 62); ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
    ax.set_xlabel(r"$\vartheta$ (degrees)")
    ax.set_ylabel(r"$10^3\,C$")
    save(fig, "kasner_C_arc")

    fit = res["fits"]["K2K3"]
    K = np.array([e["KT4"] for e in arc]); Ca = np.abs(C); err = np.array([e["err"] for e in arc])
    c0, c1 = fit["c0"], fit["c1"]
    fig, ax = plt.subplots(figsize=(W, H))
    KKK = np.exp(np.linspace(np.log(0.02), np.log(2.6), 200))
    ax.loglog(KKK, np.abs(KKK**2 * (c0 + c1 * KKK)), color=SERIES[1], lw=1.0,
              label=r"$(KT^4)^2\,(\sigma_0+\sigma_1KT^4)$")
    eb(ax, K, Ca, err, fmt="o", color=SERIES[0], label=r"$|C|$ on the vacuum circle")
    ax.annotate("Schwarzschild", (K[0], Ca[0]), xytext=(0.30, 1.6e-3), color=INK2, fontsize=6.5,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.set_xlim(0.02, 3.5); ax.set_ylim(1e-7, 4e-3)
    ax.set_xlabel(r"$KT^4=-16\,p_1p_2p_3$")
    ax.set_ylabel(r"$|C|$")
    ax.legend(loc="lower right")
    save(fig, "kasner_C_vs_K")

    zs = res["zeros"]
    psi_z = np.array([z["psi"] for z in zs] + [60.0]); lam_z = np.array([z["lam"] for z in zs] + [0.1835])
    lam = np.interp(psi, psi_z, lam_z)
    pred = 3 * np.abs(C) / (4 * lam)
    fig, ax = plt.subplots(figsize=(W, H))
    ax.axhline(0, color=AXIS, lw=0.7)
    ax.plot(pp, PchipInterpolator(np.r_[psi, 60.0], np.r_[pred, 0.0] * 1e3)(pp), "-", color=SERIES[1], lw=1.0,
            label=r"first order, $3|C_{\rm vac}|/(4\Lambda)$")
    ax.plot(psi_z[:-1], np.array([z["s_star"] - 1 for z in zs]) * 1e3, "o", color=SERIES[0], ms=4,
            mec="white", mew=0.5, label=r"computed zero of $C$")
    ax.plot([60.0], [0.0], "s", color=SERIES[0], ms=4, mec="white", mew=0.5)
    ax.set_xlim(-2, 62); ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
    ax.set_ylim(-0.25, 4.6)
    ax.set_xlabel(r"$\vartheta$ (degrees)")
    ax.set_ylabel(r"$10^3\,(\varrho^*-1)$")
    ax.legend(loc="upper right")
    save(fig, "kasner_C_zero_curve")


# ----------------------------------------------------------------------------------------------- Kasner: G
def kasner_G_cumulative():
    base = jload(os.path.join(KK, "drag_baseline.json")); z = np.load(os.path.join(KK, "drag_baseline.npz"))
    for key, total, name, lab in (("m", base["G_milne_total"], "kasner_G_cumulative_milne", r"Milne $(1,0,0)$"),
                                  ("k", base["G_kasner"], "kasner_G_cumulative_kasner",
                                   r"Kasner $(-\frac{1}{3},\frac{2}{3},\frac{2}{3})$")):
        c, w, I = z["c_" + key], z["w_" + key], z["I_" + key]
        o = np.argsort(c)
        cum = np.cumsum((w * I)[o]) / (2 * np.pi**2)
        fig, ax = plt.subplots(figsize=(W, H))
        ax.axhline(0, color=AXIS, lw=0.7)
        ax.plot(c[o], cum * 1e3, "-", color=SERIES[0], lw=1.1, label=lab)
        ax.axhline(total * 1e3, color=SERIES[1], lw=0.9, ls="--", label=r"total, $G$")
        ax.set_xlabel(r"$c=k_z/k$")
        ax.set_ylabel(r"$10^3\,(2\pi^2 v_0q)^{-1}\int_0^cI_G(c^\prime)\,dc^\prime$")
        ax.legend(loc="best")
        save(fig, name)


# ----------------------------------------------------------------------------------------------- exterior
def schw_exterior():
    from bb_digitized import R as R_BB, FT as FT_BB, FR as FR_BB
    ex = jload(os.path.join(PL, "exterior_F2.json"))
    p = ex["points"]
    r = np.array([x["r"] for x in p])
    vb, ebb = ex["bb_horizon"]
    for comp, bb, name, ylab in (("fr", FR_BB, "schw_ext_frstar", r"$10^4\,f_{r^*}\;(q^2/M^2)$"),
                                 ("ft", FT_BB, "schw_ext_ft", r"$10^4\,f_{t}\;(q^2/M^2)$")):
        v = np.array([x[comp] for x in p]) * 1e4; e = np.array([x[comp + "_err"] for x in p]) * 1e4
        hz = ex["horizon"]
        fig, ax = plt.subplots(figsize=(W, H))
        ax.axhline(0, color=AXIS, lw=0.7)
        ax.plot(r, v, "-", color=SERIES[0], lw=0.7, alpha=0.6)
        eb(ax, r, v, e, fmt="o", color=SERIES[0], label="this work")
        ax.plot(R_BB, bb * 1e4, "s", mfc="none", mec=SERIES[1], ms=4.5, mew=0.9, label="Barack and Burko")
        ax.errorbar([2.0], [vb * 1e4], yerr=[ebb * 1e4], fmt="D", mfc="none", mec=SERIES[1], ecolor=SERIES[1], ms=4,
                    mew=0.9, elinewidth=0.7, capsize=0, label="Barack and Burko, horizon")
        ax.set_xscale("log")
        logx_ticks(ax, [2, 3, 4, 5, 7, 10, 15, 20, 30])
        ax.set_xlabel(r"$r/M$"); ax.set_ylabel(ylab)
        ax.legend(loc="upper right")
        save(fig, name)

    for rr, comp, name in ((3.6, "fr", "schw_ext_partial_frstar"), (2.005, "ft", "schw_ext_partial_ft")):
        q = [x for x in p if abs(x["r"] - rr) < 1e-9][0]
        L = np.arange(6, 26)
        sub = "t" if comp == "ft" else "r^*"
        fig, ax = plt.subplots(figsize=(W, H))
        if q["bb_" + comp] is not None:
            ax.axhline(q["bb_" + comp] * 1e4, color=SERIES[1], lw=0.9, ls="--", label="Barack and Burko")
        else:
            ax.axhspan((vb - ebb) * 1e4, (vb + ebb) * 1e4, color=GRID, alpha=0.9, lw=0)
            ax.axhline(vb * 1e4, color=SERIES[1], lw=0.9, ls="--", label="Barack and Burko, horizon")
        ax.plot(L, np.array(q[comp + "_partial"]) * 1e4, "o-", color=SERIES[0], ms=3, lw=1.0, mec="white", mew=0.4,
                label=r"Richardson, $h=M/320$ and $M/160$")
        ax.plot(L, np.array(q[comp + "_partial_prev"]) * 1e4, "s-", color=BLUES[0], ms=3, lw=1.0, mec="white",
                mew=0.4, label=r"Richardson, $h=M/160$ and $M/80$")
        ax.set_xlabel(r"$L$"); ax.xaxis.set_major_locator(mt.MultipleLocator(5))
        ax.set_ylabel(rf"$10^4\,\mathcal{{S}}_{{{sub}}}(L)\;(q^2/M^2)$")
        ax.legend(loc="best", title=rf"$r={rr:g}M$", title_fontsize=7)
        save(fig, name)


def schw_F2_plateaus():
    f2 = jload(os.path.join(PL, "f2_check.json"))
    for key, name in (("u", "schw_F2_exterior_u"), ("e", "schw_F2_exterior_e")):
        fig, ax = plt.subplots(figsize=(W, H))
        ax.axhline(1.0, color=AXIS, lw=0.8)
        for i, e in enumerate(f2["exterior"]):
            Pl = np.array(e["Pu" if key == "u" else "Pe"]); th = e["Pu_th" if key == "u" else "Pe_th"]
            l = np.arange(Pl.size); m = (l >= 2) & (l <= 20)
            ax.plot(l[m], Pl[m] / th, "-", color=SERIES[i % 6], lw=1.0, marker=MARK[i % 6], ms=2.8,
                    mec="white", mew=0.3, label=f"$r={e['r']:g}M$")
        ax.set_ylim(0.6, 1.3)
        ax.set_xlabel(r"$\ell$"); ax.xaxis.set_major_locator(mt.MultipleLocator(5))
        proj = "u" if key == "u" else r"\tilde e"
        ax.set_ylabel(rf"$\Pi^{{{'u' if key == 'u' else 'e'}}}_\ell\,/\,{proj}\cdot F_{{[2]}}$")
        ax.legend(ncol=2, loc="lower right")
        save(fig, name)
    # inside: full-history modes (F60 for l <= 60, D1 above) at eight of the 46 interior radii; each curve stops
    # where the mesh correction of Pi_l exceeds 2% of the plateau value (../analysis/plateaus_interior.py)
    pin = jload(os.path.join(AN, "plateaus_interior.json"))
    for key, name, ylim in (("u", "schw_F2_interior_u", (-0.6, 1.6)), ("e", "schw_F2_interior_e", (-1.2, 1.6))):
        fig, ax = plt.subplots(figsize=(W, H))
        ax.axhline(1.0, color=AXIS, lw=0.8)
        for i, q in enumerate(pin):
            Pl = np.array(q[f"P{key}"]); rt = q["rt"]; l = np.arange(Pl.size)
            m = (l >= 1) & (l <= q[f"L{key}"])
            col = (BLUES + ["#0a2a55", "#061a36"])[i % 8]
            ax.plot(l[m] / rt, Pl[m], "-", color=col, lw=1.0, marker=MARK[i % 8], ms=2.6,
                    markevery=max(1, m.sum() // 12), mec="white", mew=0.3, label=f"$r={q['r']:.3g}M$")
        ax.set_xscale("log"); ax.set_ylim(*ylim)
        ax.set_xlabel(r"$\ell\,\tau_s/r$")
        proj = "u" if key == "u" else r"\tilde e"
        ax.set_ylabel(rf"$\Pi^{{{'u' if key == 'u' else 'e'}}}_\ell\,/\,{proj}\cdot F_{{[2]}}$")
        ax.legend(ncol=2, loc="upper left")
        save(fig, name)


# ----------------------------------------------------------------------------------------------- field
def best(p, i):
    q = p.get("full")                       # full history (F60 and D1): the default when present
    if q is not None and np.isfinite(q["val"][i]):
        return q["val"][i], q["err"][i], "FH"
    h = p.get("hybrid"); f = p.get("full_only")
    cands = []
    if f is not None and np.isfinite(f["val"][i]):
        cands.append((f["err"][i], f["val"][i], "F"))
    if h is not None and np.isfinite(h["val"][i]):
        cands.append((h["err"][i] * 1.0001, h["val"][i], "H"))
    cands.sort()
    return cands[0][1], cands[0][0], cands[0][2]


def schw_field():
    res = jload(os.path.join(PL, "interior_results.json"))
    exf = jload(os.path.join(PL, "exterior_field.json"))
    hist = jload(os.path.join(AN, "history_runs_psum.json"))
    hfit = jload(os.path.join(AN, "history_fits.json"))
    der = jload(os.path.join(PL, "derived.json"))
    # global view: Phi^R > 0 from release to r ~ 0.08M
    fig, ax = plt.subplots(figsize=(W, H))
    pts = [x for x in exf["points"] if x["r"] > 2.0]
    re_ = np.array([x["r"] for x in pts]); ve = np.array([x["PhiR"] for x in pts])
    ee = np.array([x["err"] for x in pts])
    ri = np.array([p["r"] for p in res["points"]])
    vi = np.array([best(p, 0)[0] for p in res["points"]]); ei = np.array([best(p, 0)[1] for p in res["points"]])
    ax.axvline(2.0, color=MUTED, lw=0.7, ls=":")
    ax.text(2.1, 4e-5, "horizon", color=INK2, fontsize=6.5, ha="left", rotation=90)
    eb(ax, re_, ve, ee, fmt="o", color=SERIES[0], label="outside the horizon")
    m = vi > 0
    eb(ax, ri[m], vi[m], ei[m], fmt="s", color=SERIES[2], label="inside the horizon")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
    logx_ticks(ax, [0.1, 0.2, 0.5, 1, 2, 5, 10, 20])
    ax.set_xlabel(r"$r/M$"); ax.set_ylabel(r"$\Phi^{\rm R}\;(q/M)$")
    ax.legend(loc="upper left")
    save(fig, "schw_PhiR_plunge")

    # tau Phi / C near the singularity: plunge and the three E = 1 histories
    fig, ax = plt.subplots(figsize=(W, H))
    ax.axhline(1.0, color=SERIES[1], lw=0.9, ls="--", label="Kasner")
    t = np.array([p["tau_s"] for p in res["points"]])
    sel = ri <= 0.105
    eb(ax, t[sel], t[sel] * vi[sel] / C_KASNER, t[sel] * ei[sel] / abs(C_KASNER), fmt="o", color=SERIES[0],
       label=r"plunge, $E=0.9705$")
    labs = {"A": r"$E=1$, H1", "B": r"$E=1$, H2", "C": r"$E=1$, H3"}
    for i, (lab, o) in enumerate(hist["runs"].items()):
        tt = np.array(o["tau"]); y = tt * np.array(o["PhiR"]) / C_KASNER; e = tt * np.array(o["dPhiR"]) / abs(C_KASNER)
        eb(ax, tt, y, e, fmt=MARK[i + 1], color=[SERIES[2], SERIES[3], SERIES[4]][i], ms=3, label=labs[lab])
    ax.set_xscale("log"); ax.invert_xaxis()
    ax.set_ylim(-0.35, 1.12)
    ax.set_xlabel(r"$\tau_s/M$"); ax.set_ylabel(r"$\tau_s\Phi^{\rm R}/(Cq)$")
    ax.legend(loc="lower right")
    save(fig, "schw_PhiR_kasner")

    # approach to the Kasner value
    fig, ax = plt.subplots(figsize=(W, H))
    r = np.array(der["r"]); tt = np.array(der["tau"]); y = np.array(der["y"]); ey = np.array(der["ey"])
    m = r <= 0.0519
    eb(ax, tt[m], 1 - y[m], ey[m], fmt="o", color=SERIES[0], label="plunge")
    c = hfit["single"]["plunge|pow2"]["coef"]
    tg = np.geomspace(tt[m].min(), tt[m].max(), 200)
    ax.plot(tg, 1 - (c[0] + c[1] * tg**(2 / 3) + c[2] * tg**(4 / 3)), "-", color=SERIES[0], lw=0.8)
    for i, (lab, o) in enumerate(hist["runs"].items()):
        t2 = np.array(o["tau"]); y2 = t2 * np.array(o["PhiR"]) / C_KASNER; e2 = t2 * np.array(o["dPhiR"]) / abs(C_KASNER)
        col = [SERIES[2], SERIES[3], SERIES[4]][i]
        eb(ax, t2, 1 - y2, e2, fmt=MARK[i + 1], color=col, ms=3, label={"A": "H1", "B": "H2", "C": "H3"}[lab])
        cc = hfit["single"][f"{lab}|pow2"]["coef"]
        tg = np.geomspace(t2.min(), t2.max(), 100)
        ax.plot(tg, 1 - (cc[0] + cc[1] * tg**(2 / 3) + cc[2] * tg**(4 / 3)), "-", color=col, lw=0.8)
    k = np.argmax(tt[m]); t0, y0 = tt[m][k], 1 - y[m][k]
    tg = np.geomspace(1e-5, 6e-3, 50)
    ax.plot(tg, 0.6 * y0 * (tg / t0)**(2 / 3), ":", color=INK2, lw=1.0, label=r"slope $2/3$")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
    ax.set_xlabel(r"$\tau_s/M$"); ax.set_ylabel(r"$1-\tau_s\Phi^{\rm R}/(Cq)$")
    ax.legend(loc="lower left", ncol=2)
    save(fig, "schw_PhiR_approach")


def schw_transients():
    """mode-by-mode differences of psi_l at r = 0.0101M (../analysis/overlap_checks.py): full history minus S1,
    S1 - S2 and S3 - S4, with the mesh corrections of S1 and of the full history, as envelopes over five modes."""
    t = jload(os.path.join(AN, "overlap_checks.json"))["transients_fig"]
    fig, ax = plt.subplots(figsize=(W, H))
    curves = (("FH_S1", r"F $-$ S1", SERIES[0], "-"), ("S1_S2", r"S1 $-$ S2", SERIES[1], "-"),
              ("S3_S4", r"S3 $-$ S4", SERIES[2], "-"), ("mesh_S1", "mesh correction, S1", INK2, "--"),
              ("mesh_FH", "mesh correction, F", MUTED, ":"))
    for key, lab, col, ls in curves:
        d = np.array(t[key]); l = np.arange(d.size)
        env = np.array([np.nanmax(d[max(0, k - 2):k + 3]) for k in l])
        ax.plot(l[1:], env[1:], ls, color=col, lw=1.0, label=lab)
    ax.set_yscale("log"); ax.set_xscale("log")
    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel(r"$|\Delta\psi_\ell|\;(q)$")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.43), title=rf"$r={t['r']:.3g}M$", title_fontsize=7)
    save(fig, "schw_transients")


# ----------------------------------------------------------------------------------------------- force inside
def schw_force_interior():
    d = jload(os.path.join(PL, "derived_F2.json"))
    t = np.array(d["tau"]); r = np.array(d["r"])
    y = np.array(d["uf_tau2_over_C"]); e = np.array(d["uf_err_tau2_over_C"]); yf = np.array(d["uf_field_tau2_over_C"])
    # for r <= 0.05M the derivative of the field comes from local fits to the field (../analysis/field_derivative.py)
    c2 = jload(os.path.join(AN, "field_derivative.json"))
    rc = np.array(c2["r"]); fc = np.array(c2["field"])
    for rr, v in zip(rc, fc):
        if rr <= 0.05:
            yf[np.argmin(np.abs(r - rr))] = v
    fig, ax = plt.subplots(figsize=(W, H))
    ax.axhline(1.0, color=SERIES[1], lw=0.9, ls="--", label="Kasner")
    ax.axhline(0.0, color=AXIS, lw=0.7)
    ax.plot(t, yf, "-", color=INK2, lw=0.9, label=r"$q\,d\Phi^{\rm R}/d\tau$ from the field")
    eb(ax, t, y, e, fmt="o", color=SERIES[0], ms=3, label=r"mode sum of $u\cdot f$")
    ax.set_xscale("log"); ax.invert_xaxis()
    ax.set_xlabel(r"$\tau_s/M$"); ax.set_ylabel(r"$\tau_s^2\,u\cdot f/(Cq^2)$")
    ax.legend(loc="lower right")
    save(fig, "schw_uf_interior")

    ef = np.array(d["ef"]); ee = np.array(d["ef_err"])
    fig, ax = plt.subplots(figsize=(W, H))
    pos = ef > 0
    ok = ee < np.abs(ef)
    eb(ax, t[pos & ok], ef[pos & ok], ee[pos & ok], fmt="o", color=SERIES[0], ms=3, label=r"$\tilde e\cdot f>0$")
    eb(ax, t[~pos & ok], -ef[~pos & ok], ee[~pos & ok], fmt="o", color=SERIES[0], mfc="white", mec=SERIES[0],
       ms=3, label=r"$\tilde e\cdot f<0$")
    sel = pos & (r <= d["R_PL"])
    tg = np.geomspace(t[sel].min(), t[sel].max(), 50)
    k = np.argmin(t[sel]); t0, y0 = t[sel][k], ef[sel][k]
    ax.plot(tg, y0 * (tg / t0)**d["ef_slope"], "-", color=INK2, lw=0.9, label=r"power-law fit, $r\leq0.01M$")
    tg2 = np.geomspace(1.5e-5, 2e-2, 50)
    ax.plot(tg2, 2.0 * y0 * (tg2 / t0)**(-5 / 3), ":", color=SERIES[1], lw=1.0, label=r"slope $-5/3$")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
    ax.set_xlabel(r"$\tau_s/M$"); ax.set_ylabel(r"$|\tilde e\cdot f|\;(q^2/M^2)$")
    ax.legend(loc="upper left")
    save(fig, "schw_ef_loglog")

    tk = np.array(d["K_tau"]); K = np.array(d["K_val"]); eK = np.array(d["K_err"])
    cmp = jload(os.path.join(KK, "compare_schw.json"))
    fig, ax = plt.subplots(figsize=(W, H))
    ax.axhline(cmp["K0_kasner"] * 1e4, color=SERIES[1], lw=0.9, ls="--", label="Kasner")
    eb(ax, tk, K * 1e4, eK * 1e4, fmt="o", color=SERIES[0], ms=3, label=r"mode sum")
    tg = np.geomspace(tk.min() / 2, tk.max(), 200)
    ax.plot(tg, (d["K0"] + d["K1"] * tg**(2 / 3)) * 1e4, "-", color=INK2, lw=0.9, label=r"fit, $\epsilon_0+\epsilon_1\tau_s^{2/3}$")
    ax.set_xscale("log"); ax.invert_xaxis()
    ax.set_xlabel(r"$\tau_s/M$"); ax.set_ylabel(r"$10^4\,\tilde e\cdot f\,\tau_s^{5/3}\;(q^2M^{-1/3})$")
    ax.legend(loc="lower right")
    save(fig, "schw_ef_scaled")

    kap = np.array(d["kappa"]) * 1e4; ek = np.array(d["kappa_err"]) * 1e4
    show = (r <= 0.1) & (ef > 0); fit = (r <= cmp["r_max"]) & (ef > 0)
    x = t**(2 / 3)
    fig, ax = plt.subplots(figsize=(W, H))
    eb(ax, x[fit], kap[fit], ek[fit], fmt="o", color=SERIES[0], ms=3, label=r"Schwarzschild, $r\leq0.05M$")
    rest = show & ~fit
    eb(ax, x[rest], kap[rest], ek[rest], fmt="o", mfc="white", mec=SERIES[0], color=SERIES[0], ms=3,
       label=r"Schwarzschild, $0.05M<r\leq0.1M$")
    xx = np.linspace(0, x[show].max() * 1.02, 100)
    ax.plot(xx, (cmp["kappa0_schw"] + cmp["kappa1_schw"] * xx) * 1e4, "-", color=SERIES[0], lw=0.9,
            label=r"$\kappa_0+\kappa_1\tau_s^{2/3}$")
    ax.plot([0], [cmp["kappa_kasner"] * 1e4], "D", color=SERIES[1], ms=5, mec="white", mew=0.6, zorder=5,
            label=r"Kasner")
    ax.set_xlim(-0.002, x[show].max() * 1.05)
    ax.set_xlabel(r"$(\tau_s/M)^{2/3}$"); ax.set_ylabel(r"$10^4\,\tilde e\cdot f\,\tau_s^2/(q^2v)$")
    ax.legend(loc="lower left")
    save(fig, "schw_kappa")

    fig, ax = plt.subplots(figsize=(W, H))
    ax.axhline(0.1, color=AXIS, lw=0.7, ls="--")
    ax.plot(r, d["uf_relerr_old"], "o-", color=SERIES[0], ms=2.5, lw=0.7, alpha=0.4, mec="white", mew=0.3,
            label=r"$u\cdot f$, coefficient fitted")
    ax.plot(r, d["ef_relerr_old"], "s-", color=SERIES[1], ms=2.5, lw=0.7, alpha=0.4, mec="white", mew=0.3,
            label=r"$\tilde e\cdot f$, coefficient fitted")
    ax.plot(r, d["uf_relerr"], "o-", color=SERIES[0], ms=3, lw=1.1, mec="white", mew=0.4,
            label=r"$u\cdot f$, $F_{[2]}$ subtracted")
    ax.plot(r, d["ef_relerr"], "s-", color=SERIES[1], ms=3, lw=1.1, mec="white", mew=0.4,
            label=r"$\tilde e\cdot f$, $F_{[2]}$ subtracted")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
    ax.set_xlabel(r"$r/M$"); ax.set_ylabel("estimated relative error")
    ax.legend(loc="upper left", ncol=1)
    save(fig, "schw_force_errors")


# ----------------------------------------------------------------------------------------------- systematics
def schw_realizations():
    """scatter of the extrapolated coefficients over realizations of the data (../analysis/realizations_all.json),
    fit windows, and closures of the sums (../analysis/sum_closures.json)."""
    allr = jload(os.path.join(AN, "realizations_all.json"))
    clo = jload(os.path.join(AN, "sum_closures.json"))["fits"]
    wins = ("default", "tau<5e-4", "narrow", "inner cut")
    main = lambda lst: lst
    isdef = lambda x: (x.get("Fm", "best") == "best" and x.get("Dm", "best") == "best" and x.get("Ls", 60) == 60
                       and x.get("c") == 8.0 and x.get("Lmax") in (640, None) and x.get("mesh", "Pb") == "Pb")
    rng = np.random.default_rng(1)

    def column(ax, x, vals, allwin, dflt, col, clos=(), bound=None):
        ax.plot([x, x], [min(allwin), max(allwin)], "-", color=col, lw=3.2, alpha=0.25, solid_capstyle="butt")
        ax.plot(x + rng.uniform(-0.07, 0.07, len(vals)), vals, "o", color=col, ms=1.6, alpha=0.45, mew=0)
        ax.plot([x], [dflt], "o", color=col, ms=4.5, mec="white", mew=0.6, zorder=5)
        for c in clos:
            ax.plot([x + 0.13], [c], "_", color=INK, ms=5, mew=1.0, zorder=6)
        if bound is not None:
            ax.plot([x + 0.13], [bound], "v", color=INK, ms=3.2, mfc="white", mew=0.7, zorder=6)

    # left: zeta_0 for each data set and the joint fit, models A and D
    fig, ax = plt.subplots(figsize=(W, H))
    ax.axhline(1.0, color=SERIES[1], lw=0.9, ls="--", zorder=1.8)
    cats = [("Plunge", "zeta", "plunge"), ("H1", "zeta", "H1"), ("H2", "zeta", "H2"), ("H3", "zeta", "H3"),
            ("Joint", "zeta_joint", None)]
    for i, (lab, grp, head) in enumerate(cats):
        for mod, dx, col in (("A", -0.17, SERIES[0]), ("D", 0.17, SERIES[2])):
            key = (lambda wn: f"{head}|{mod}|{wn}") if head else (lambda wn: f"{mod}|{wn}")
            lst = main(allr[grp][key("default")])
            vals = [x["c0"] for x in lst]
            allwin = [x["c0"] for wn in wins for x in main(allr[grp][key(wn)])]
            dflt = [x["c0"] for x in lst if isdef(x)][0]
            cname = f"zeta0 {head if head else 'joint'} {mod}"
            column(ax, i + dx, vals, allwin, dflt, col, clos=(clo["geo-res"][cname], clo["alg-6-10"][cname]),
                   bound=clo["alg-res"][cname])
    ax.set_xticks(range(len(cats))); ax.set_xticklabels([c[0] for c in cats])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(r"$\zeta_0$")
    hs = [plt.Line2D([], [], color=SERIES[0], marker="o", ls="", ms=3.5, mec="white", mew=0.5, label="model A"),
          plt.Line2D([], [], color=SERIES[2], marker="o", ls="", ms=3.5, mec="white", mew=0.5, label="model D"),
          plt.Line2D([], [], color=INK, marker="_", ls="", ms=5, mew=1.0, label="closures"),
          plt.Line2D([], [], color=INK, marker="v", ls="", ms=3.2, mfc="white", mew=0.7, label="algebraic bound"),
          plt.Line2D([], [], color=SERIES[1], ls="--", lw=0.9, label="Kasner")]
    ax.legend(handles=hs, loc="upper left", ncol=2, columnspacing=0.8, handletextpad=0.3)
    ax.set_ylim(0.925, 1.085)
    save(fig, "schw_zeta_realizations")

    # right: force coefficients of the plunge, normalized to the Kasner values
    KAP, EPS = 7.07096876e-4, 6.2350e-4
    fig, ax = plt.subplots(figsize=(W, H))
    ax.axhline(1.0, color=SERIES[1], lw=0.9, ls="--", zorder=1.8)
    cats = [(r"$\xi_0$", "xi", "A", 1.0, "xi0 A"), (r"$\kappa_0/\kappa$", "kappa", "lin", KAP, "kappa0/kappa_K"),
            (r"$\varepsilon_0/0.8818\kappa$", "eps", "lin", EPS, "eps0/eps_K"),
            (r"$s/(-5/3)$", "slope", None, -5 / 3, None)]
    for i, (lab, grp, mod, norm, cname) in enumerate(cats):
        if grp == "slope":
            lst = main(allr["slope"]["r<=0.01"]); vals = [x["c0"] / norm for x in lst]; allwin = vals
        else:
            lst = main(allr[grp][f"{mod}|default"]); vals = [x["c0"] / norm for x in lst]
            allwin = [x["c0"] / norm for wn in wins for x in main(allr[grp][f"{mod}|{wn}"])]
        dflt = [x["c0"] / norm for x in lst if isdef(x)][0]
        clos = () if cname is None else (clo["geo-res"][cname], clo["alg-6-10"][cname])
        bound = None if cname is None else clo["alg-res"][cname]
        column(ax, i, vals, allwin, dflt, SERIES[0], clos=clos, bound=bound)
    ax.set_xticks(range(len(cats))); ax.set_xticklabels([c[0] for c in cats])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("ratio to the Kasner value")
    ax.set_ylim(0.95, 1.10)
    save(fig, "schw_force_realizations")


# ----------------------------------------------------------------------------------------------- Kasner: switch-on
def kasner_switch_on():
    s = jload(os.path.join(D2, "d2_summary.json"))
    G_K = 3.047006186e-4
    # left: relative changes of C and G against T_on, with the asymptotic forms
    fig, ax = plt.subplots(figsize=(W, H))
    T = np.array(s["S1"]["T_on"])
    TC = np.logspace(np.log10(500), 6.15, 300); TG = np.logspace(np.log10(5000), 6.15, 300)
    # open (larger) markers for Delta s_on = 2 drawn first, filled (smaller) ones for Delta s_on = 4 on top
    for lab, mfc, ls, msc, msg, zo in (("S2", "white", "--", 5.2, 4.6, 3), ("S1", None, "-", 3.0, 2.7, 4)):
        o = s[lab]
        ax.plot(T, np.abs(o["dC_rel"]), "o", color=SERIES[0], mfc=mfc or SERIES[0], mec=SERIES[0], mew=0.8, ms=msc,
                zorder=zo)
        ax.plot(T, np.abs(o["dG_rel"]), "s", color=SERIES[1], mfc=mfc or SERIES[1], mec=SERIES[1], mew=0.8, ms=msg,
                zorder=zo)
        aC = (o["A"] * np.log(TC) + o["B"]) / TC / abs(C_KASNER)
        aG = (o["Ap"] * np.log(TG) + o["Bp"]) / TG**2 / G_K
        ax.plot(TC, np.abs(aC), ls, color=SERIES[0], lw=0.8, zorder=2)
        ax.plot(TG, np.abs(aG), ls, color=SERIES[1], lw=0.8, zorder=2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(6, 1.6e6); ax.set_ylim(1e-10, 3)
    ax.set_xlabel(r"$T_{\rm on}$"); ax.set_ylabel("relative change")
    hs = [plt.Line2D([], [], color=SERIES[0], marker="o", ls="", ms=4, label=r"$\delta C/|C|$"),
          plt.Line2D([], [], color=SERIES[1], marker="s", ls="", ms=3.6, label=r"$|\delta G|/G$"),
          plt.Line2D([], [], color=INK2, marker="o", ls="-", lw=0.8, ms=3.0, label=r"$\Delta s_{\rm on}=4$"),
          plt.Line2D([], [], color=INK2, marker="o", ls="--", lw=0.8, ms=5.2, mfc="white", label=r"$\Delta s_{\rm on}=2$")]
    ax.legend(handles=hs, loc="lower left", ncol=2, columnspacing=0.8, handletextpad=0.3)
    ax.yaxis.set_major_locator(mt.LogLocator(base=10, numticks=12))
    ax.yaxis.set_minor_formatter(mt.NullFormatter())
    save(fig, "kasner_switch_on_relative")

    # right: cumulative integral over the scaled transverse wave number, Kasner and Milne
    fig, ax = plt.subplots(figsize=(W, H))
    ax.axhline(0, color=AXIS, lw=0.7)
    for raw, j, col, ls, lab in (("raw_kasD4b20.npz", 2, SERIES[0], "-", r"Kasner, $T_{\rm on}=10^3$"),
                                 ("raw_milD4b20.npz", 0, SERIES[1], "--", r"Milne, $T_{\rm on}=10$"),
                                 ("raw_milD4b20.npz", 2, SERIES[1], "-", r"Milne, $T_{\rm on}=10^3$")):
        z = np.load(os.path.join(D2, raw))
        b, Wn, u = z["b"], z["W"], z["out"][:, j, 0]
        bu, inv = np.unique(b, return_inverse=True)
        per = np.bincount(inv, weights=Wn * u)
        cum = np.cumsum(per)
        if "mil" in raw:
            # part with k_perp below the grid, from the linear decrease of the integrand there
            cum = cum + cum[np.searchsorted(bu, np.exp(-12.0)) - 1] / (np.e**2 - 1)
        ax.plot(bu, cum, ls, color=col, lw=1.0, label=lab)
        ax.plot([bu[-1]], [cum[-1]], "o", color=col, ms=3.2, mec="white", mew=0.5)
    ax.set_xscale("log"); ax.set_xlim(1e-5, 300)
    ax.set_xlabel(r"$\tilde k_\perp$")
    ax.set_ylabel(r"$\int_0^{\tilde k_\perp}\!\tilde k_\perp'd\tilde k_\perp'\!\int_0^\infty\!d\tilde k_z\,\Delta\tilde\phi$")
    ax.legend(loc="upper left")
    save(fig, "kasner_switch_on_cumulative")


if __name__ == "__main__":
    which = sys.argv[1:] or ["all"]
    jobs = dict(kasner_C_cumulative=kasner_C_cumulative, kasner_C_family=kasner_C_family,
                kasner_C_local_tail=kasner_C_local_tail, kasner_C_circle=kasner_C_circle,
                kasner_G_cumulative=kasner_G_cumulative, kasner_switch_on=kasner_switch_on,
                schw_exterior=schw_exterior,
                schw_F2_plateaus=schw_F2_plateaus, schw_field=schw_field, schw_transients=schw_transients,
                schw_force_interior=schw_force_interior, schw_realizations=schw_realizations)
    for k, f in jobs.items():
        if "all" in which or k in which:
            f(); print("done", k)
