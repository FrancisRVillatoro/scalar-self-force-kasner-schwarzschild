r"""
C1: scatter of the extrapolated coefficients over realizations of the data and of the fit.

Data realizations of the plunge (full history: F60 for l <= Ls, D1 above): mesh of F60 (Richardson, finest),
mesh of D1 (Richardson, finest), splice Ls = 40, 50, 60 between F60 and D1, cut c = 6, 8, 10 in L* = c r/tau_s,
last mode Lmax = 640 or 400 (72 realizations).
Runs H1 to H3: mesh (Richardson N2-N3, Richardson N1-N3, finest), c = 6, 8, 10, Lmax = all or 300.
Joint fits pair each plunge realization with the H realizations of the same cut and mesh class (Richardson of
D1 with Pb, finest grid of D1 with the finest grid of the H runs) and last mode (640 with all, 400 with 300).
Fit windows (plunge | H): default (0.0011-0.0519 | 0.0021-0.0161), tau_s < 5e-4 M (0.0011-0.0104 |
0.0021-0.0104), narrow (0.0011-0.0317 | 0.0021-0.0121), inner cut (0.0021-0.0519 | 0.0029-0.0161).
Weights: the default pointwise errors, the same for every realization.
Models for tau Phi^R/(Cq): B, A, A3 (powers of tau^{2/3}), C (history terms), D (C + tau^{2/3}); for
tau^2 u.f/(Cq^2): B, A, A3, C (tau), D (tau, tau^{2/3}); for kappa and e.f tau^{5/3}: lin, quad, lin+tau.
Usage: python3 realizations.py  ->  realizations.json, realizations_all.json (stdout: log)
"""
import itertools
import json
import numpy as np
from resum_lib import Plunge, FullHistory, HRun, plunge_defaults, wls, joint_intercept, C_K, SUB

WIN_P = {"default": (0.0011, 0.0519), "tau<5e-4": (0.0011, 0.0104), "narrow": (0.0011, 0.0317),
         "inner cut": (0.0021, 0.0519)}
WIN_P_FORCE = {"default": (0.0011, 0.0500), "tau<5e-4": (0.0011, 0.0104), "narrow": (0.0011, 0.0317),
               "inner cut": (0.0021, 0.0500)}
WIN_H = {"default": (0.0021, 0.0161), "tau<5e-4": (0.0021, 0.0104), "narrow": (0.0021, 0.0121),
         "inner cut": (0.0029, 0.0161)}
MODELS_Z = ("B", "A", "A3", "C", "D")
SUB_XI = {"B": lambda t: [t**(2 / 3)], "A": lambda t: [t**(2 / 3), t**(4 / 3)],
          "A3": lambda t: [t**(2 / 3), t**(4 / 3), t**2], "C": lambda t: [t], "D": lambda t: [t, t**(2 / 3)]}
SUB_K = {"lin": lambda t: [t**(2 / 3)], "quad": lambda t: [t**(2 / 3), t**(4 / 3)],
         "lin+tau": lambda t: [t**(2 / 3), t]}
BASE = dict(Fm="best", Dm="best", Ls=60, c=8.0, Lmax=640)


def fit0(t, y, e, sub):
    A = np.array([np.ones_like(t)] + sub(t)).T
    c, ce, chi2 = wls(A, y, e)
    return float(c[0]), float(ce[0]), chi2


def stats(v):
    v = np.asarray(v, float)
    return dict(n=int(v.size), median=float(np.median(v)), min=float(v.min()), max=float(v.max()),
                std=float(v.std()), halfrange=float(0.5 * np.ptp(v)))


if __name__ == "__main__":
    pl = Plunge()
    fh = FullHistory(pl)
    dval, derr, dsrc, _ = plunge_defaults()
    r, ts = pl.r, pl.ts
    ey = ts * derr[0] / abs(C_K)
    eu = ts**2 * derr[1] / abs(C_K)
    eef = derr[2]
    data_real = []
    for Fm, Dm, Ls, c, Lmax in itertools.product(("best", "fine"), ("best", "fine"), (40, 50, 60), (6.0, 8.0, 10.0),
                                                 (640, 400)):
        data_real.append(dict(Fm=Fm, Dm=Dm, Ls=Ls, c=c, Lmax=Lmax, v=fh.sums(c=c, Lmax=Lmax, Fm=Fm, Dm=Dm, Ls=Ls)[0]))
    default = [d for d in data_real if all(d[k] == v for k, v in BASE.items())][0]
    assert np.allclose(default["v"], dval, equal_nan=True)

    H = {n: HRun(n) for n in ("H1", "H2", "H3")}
    Hreal = {}
    for n, h in H.items():
        for mesh, c, Lmax in itertools.product(("Pb", "Pa", "fine"), (6.0, 8.0, 10.0), (None, 300)):
            Hreal[(n, mesh, c, Lmax)] = h.sums(mesh=mesh, c=c, Lmax=Lmax)
    eH = {n: h.ts * h.err_default / abs(C_K) for n, h in H.items()}

    out = dict(zeta={}, zeta_joint={}, xi={}, kappa={}, eps={}, slope={})
    meta = lambda d: dict(Fm=d["Fm"], Dm=d["Dm"], Ls=d["Ls"], c=d["c"], Lmax=d["Lmax"])
    # ---------------- zeta: individual data sets
    for d in data_real:
        y = ts * d["v"][0] / C_K
        for wn, (lo, hi) in WIN_P.items():
            m = (r >= lo) & (r <= hi) & np.isfinite(y)
            for mod in MODELS_Z:
                c0, ce, chi2 = fit0(ts[m], y[m], ey[m], SUB[mod])
                out["zeta"].setdefault(f"plunge|{mod}|{wn}", []).append(dict(c0=c0, err=ce, chi2=chi2, **meta(d)))
    for (n, mesh, c, Lmax), PhiR in Hreal.items():
        h = H[n]; y = h.ts * PhiR / C_K
        for wn, (lo, hi) in WIN_H.items():
            m = (h.r >= lo) & (h.r <= hi)
            for mod in MODELS_Z:
                c0, ce, chi2 = fit0(h.ts[m], y[m], eH[n][m], SUB[mod])
                out["zeta"].setdefault(f"{n}|{mod}|{wn}", []).append(dict(c0=c0, err=ce, chi2=chi2, mesh=mesh, c=c,
                                                                         Lmax=Lmax))
    # ---------------- zeta: joint fits
    for d in data_real:
        hmesh = "Pb" if d["Dm"] == "best" else "fine"
        Lh = None if d["Lmax"] == 640 else 300
        y = ts * d["v"][0] / C_K
        for wn in WIN_P:
            lo, hi = WIN_P[wn]; m = (r >= lo) & (r <= hi) & np.isfinite(y)
            sets = [(ts[m], y[m], ey[m])]
            for n, h in H.items():
                lo2, hi2 = WIN_H[wn]; mh = (h.r >= lo2) & (h.r <= hi2)
                yh = h.ts * Hreal[(n, hmesh, d["c"], Lh)] / C_K
                sets.append((h.ts[mh], yh[mh], eH[n][mh]))
            for mod in MODELS_Z:
                c0, ce, chi2 = joint_intercept(sets, mod)
                out["zeta_joint"].setdefault(f"{mod}|{wn}", []).append(dict(c0=float(c0), err=float(ce), chi2=chi2,
                                                                            **meta(d)))
    # ---------------- xi, kappa, eps (plunge only)
    for d in data_real:
        yu = ts**2 * d["v"][1] / C_K
        ef = d["v"][2]
        kap = ef * ts**2 / pl.v; ekap = eef * ts**2 / pl.v
        eps = ef * ts**(5 / 3); eeps = eef * ts**(5 / 3)
        for wn, (lo, hi) in WIN_P_FORCE.items():
            m = (r >= lo) & (r <= hi)
            for mod, sub in SUB_XI.items():
                mm = m & np.isfinite(yu)
                c0, ce, chi2 = fit0(ts[mm], yu[mm], eu[mm], sub)
                out["xi"].setdefault(f"{mod}|{wn}", []).append(dict(c0=c0, err=ce, chi2=chi2, **meta(d)))
            mm = m & np.isfinite(ef) & (ef > 0)
            if wn == "default":
                ms = (r <= 0.01) & np.isfinite(ef) & (ef > 0)
                A = np.vstack([np.ones(ms.sum()), np.log(ts[ms])]).T
                cs, ces, chs = wls(A, np.log(ef[ms]), eef[ms] / ef[ms])
                out["slope"].setdefault("r<=0.01", []).append(dict(c0=float(cs[1]), err=float(ces[1]), chi2=chs, **meta(d)))
            for mod, sub in SUB_K.items():
                c0, ce, chi2 = fit0(ts[mm], kap[mm], ekap[mm], sub)
                out["kappa"].setdefault(f"{mod}|{wn}", []).append(dict(c0=c0, err=ce, chi2=chi2, **meta(d)))
                c0, ce, chi2 = fit0(ts[mm], eps[mm], eeps[mm], sub)
                out["eps"].setdefault(f"{mod}|{wn}", []).append(dict(c0=c0, err=ce, chi2=chi2, **meta(d)))

    # ---------------- summaries
    summ = {grp: {key: stats([x["c0"] for x in lst]) for key, lst in out[grp].items()} for grp in out}
    union = {}
    for grp in ("zeta", "zeta_joint", "xi", "kappa", "eps"):
        heads = sorted({k.rsplit("|", 1)[0] for k in out[grp]})
        for hd in heads:
            vals = [x["c0"] for wn in WIN_P if f"{hd}|{wn}" in out[grp] for x in out[grp][f"{hd}|{wn}"]]
            union[f"{grp}|{hd}"] = stats(vals)

    def is_default(x):
        if "Dm" in x:
            return all(x[k] == v for k, v in BASE.items())
        return x.get("mesh") == "Pb" and x.get("c") == 8.0 and x.get("Lmax") is None

    dflt = {}
    for grp, lst in out.items():
        for key, l in lst.items():
            x = [y for y in l if is_default(y)][0]
            dflt[f"{grp}|{key}"] = dict(c0=x["c0"], err=x["err"], chi2=x["chi2"])
    # one factor at a time, from the default realization, default window
    STEPS = [("F60 finest mesh", dict(Fm="fine")), ("D1 finest mesh", dict(Dm="fine")), ("splice at l=40", dict(Ls=40)),
             ("splice at l=50", dict(Ls=50)), ("cut 6 r/tau", dict(c=6.0)), ("cut 10 r/tau", dict(c=10.0)),
             ("last mode 400", dict(Lmax=400))]
    HBASE = dict(mesh="Pb", c=8.0, Lmax=None)
    HSTEPS = [("Richardson N1-N3", dict(mesh="Pa")), ("finest mesh", dict(mesh="fine")), ("cut 6 r/tau", dict(c=6.0)),
              ("cut 10 r/tau", dict(c=10.0)), ("last mode 300", dict(Lmax=300))]

    def pick(lst, cond):
        for x in lst:
            if all(x.get(k) == v for k, v in cond.items()):
                return x["c0"]
        return np.nan

    oat = {}
    for grp, key in (("zeta", "plunge|A|default"), ("zeta", "plunge|D|default"), ("zeta_joint", "A|default"),
                     ("zeta_joint", "D|default"), ("xi", "A|default"), ("kappa", "lin|default"), ("eps", "lin|default")):
        lst = out[grp][key]; base = pick(lst, BASE)
        oat[f"{grp}|{key}"] = dict(default=base, steps={lab: pick(lst, {**BASE, **ch}) - base for lab, ch in STEPS})
    for n in ("H1", "H2", "H3"):
        for mod in ("A", "D"):
            lst = out["zeta"][f"{n}|{mod}|default"]; base = pick(lst, HBASE)
            oat[f"zeta|{n}|{mod}|default"] = dict(default=base, steps={lab: pick(lst, {**HBASE, **ch}) - base
                                                                       for lab, ch in HSTEPS})
    print("one factor at a time (change of the intercept from the default realization, default window)")
    for k, v in oat.items():
        sc = 1e4 if k.startswith(("kappa", "eps")) else 1.0
        print(f"  {k:28s} default {v['default']*sc:.4f}: " + ", ".join(f"{lab} {d*sc:+.4f}" for lab, d in v["steps"].items()))
    json.dump(dict(summary=summ, union=union, default=dflt, one_at_a_time=oat,
                   windows=dict(plunge=WIN_P, plunge_force=WIN_P_FORCE, H=WIN_H), base=BASE),
              open("realizations.json", "w"), indent=1)
    json.dump(out, open("realizations_all.json", "w"))
    # ---------------- printout
    for grp, scale, lab in (("zeta", 1.0, "zeta_0, individual data sets"), ("zeta_joint", 1.0, "zeta_0, joint fits"),
                            ("xi", 1.0, "xi_0"), ("kappa", 1e4, "1e4 kappa_0"), ("eps", 1e4, "1e4 eps_0"),
                            ("slope", 1.0, "d ln e.f / d ln tau_s, r <= 0.01M")):
        print(lab)
        for key, v in summ[grp].items():
            dk = dflt.get(f"{grp}|{key}", {})
            print(f"  {key:26s} default {dk.get('c0', np.nan)*scale:.4f} +- {dk.get('err', np.nan)*scale:.4f}  "
                  f"median {v['median']*scale:.4f}  range [{v['min']*scale:.4f}, {v['max']*scale:.4f}]  "
                  f"std {v['std']*scale:.4f}  n={v['n']}")
    print("unions over the four windows")
    for k, v in union.items():
        sc = 1e4 if k.startswith(("kappa", "eps")) else 1.0
        print(f"  {k:30s} median {v['median']*sc:.4f} range [{v['min']*sc:.4f}, {v['max']*sc:.4f}] std {v['std']*sc:.4f} n={v['n']}")
