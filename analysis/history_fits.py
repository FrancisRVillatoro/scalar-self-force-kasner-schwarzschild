"""Leading coefficient c0 of tau_s Phi^R / C near the singularity for the plunge and for the three E = 1
histories switched on inside the horizon (partial-sum rule for all).
Models for tau Phi/C:  pow2: c0 + c1 t^{2/3} + c2 t^{4/3};  log: c0 + a t ln t + b t;  log+pow: log + c1 t^{2/3}.
Per data set, joint (common c0, separate subleading coefficients), and differences between E = 1 histories
fitted with c/t + da ln t + db for Phi (no t^{-1/3} term expected in a difference at equal E)."""
import json
import os
import numpy as np
C = -1.011797494e-3

def wls(A, y, s):
    w = 1 / s; Aw = A * w[:, None]; yw = y * w
    c, *_ = np.linalg.lstsq(Aw, yw, rcond=None); cov = np.linalg.inv(Aw.T @ Aw); res = yw - Aw @ c
    return c, np.sqrt(np.diag(cov)), float(res @ res) / max(len(y) - A.shape[1], 1)

SUB = {"pow2": lambda t: [t**(2 / 3), t**(4 / 3)], "pow1": lambda t: [t**(2 / 3)],
       "log": lambda t: [t * np.log(t), t], "log+pow": lambda t: [t * np.log(t), t, t**(2 / 3)]}

der = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plunge", "derived.json")))
D = {"plunge": dict(r=np.array(der["r"]), t=np.array(der["tau"]), y=np.array(der["y"]), e=np.array(der["ey"]))}
h = json.load(open("history_runs_psum.json"))
for lab, o in h["runs"].items():
    t = np.array(o["tau"])
    D[lab] = dict(r=np.array(o["r"]), t=t, y=t * np.array(o["PhiR"]) / C, e=t * np.array(o["dPhiR"]) / abs(C),
                  PhiR=np.array(o["PhiR"]), dPhiR=np.array(o["dPhiR"]))
WIN = {"plunge": (0.0011, 0.0519), "A": (0.0021, 0.0161), "B": (0.0021, 0.0161), "C": (0.0021, 0.0161)}
out = {"single": {}, "joint": {}, "diff": {}, "window": WIN}
for name, d in D.items():
    m = (d["r"] >= WIN[name][0]) & (d["r"] <= WIN[name][1])
    for mn, f in SUB.items():
        A = np.array([np.ones(m.sum())] + f(d["t"][m])).T
        c, e, chi2 = wls(A, d["y"][m], d["e"][m])
        out["single"][f"{name}|{mn}"] = dict(c0=c[0], c0_err=e[0], coef=c.tolist(), chi2=chi2, n=int(m.sum()),
                                             pointwise_err_min_r=float(d["e"][m][np.argmin(d["r"][m])]))
for group, names in (("ABC", ["A", "B", "C"]), ("ABCP", ["A", "B", "C", "plunge"])):
    for mn, f in SUB.items():
        k = len(f(np.array([1.0]))); rows, ys, ss = [], [], []
        for i, name in enumerate(names):
            d = D[name]; m = (d["r"] >= WIN[name][0]) & (d["r"] <= WIN[name][1])
            sub = np.array(f(d["t"][m])).T
            B = np.zeros((m.sum(), 1 + k * len(names))); B[:, 0] = 1.0; B[:, 1 + k * i:1 + k * (i + 1)] = sub
            rows.append(B); ys.append(d["y"][m]); ss.append(d["e"][m])
        c, e, chi2 = wls(np.vstack(rows), np.concatenate(ys), np.concatenate(ss))
        out["joint"][f"{group}|{mn}"] = dict(c0=c[0], c0_err=e[0], chi2=chi2)
for a, b in (("A", "B"), ("A", "C"), ("B", "C")):
    da, db = D[a], D[b]; m = (da["r"] >= 0.0021) & (da["r"] <= 0.0161)
    t = da["t"][m]; y = da["PhiR"][m] - db["PhiR"][m]; s = np.hypot(da["dPhiR"][m], db["dPhiR"][m])
    A = np.array([1 / t, np.log(t), np.ones_like(t)]).T
    c, e, chi2 = wls(A, y, s)
    out["diff"][a + b] = dict(c_over_C=c[0] / C, err=e[0] / abs(C), dalpha=c[1], dbeta=c[2], chi2=chi2)
for k, v in out["single"].items():
    print(f"{k:16s} c0 = {v['c0']:.4f} +- {v['c0_err']:.4f}  chi2/nu = {v['chi2']:.3f}  n = {v['n']}  pointwise(rmin) = {v['pointwise_err_min_r']:.4f}  coef = {np.round(v['coef'],3)}")
for k, v in out["joint"].items():
    print(f"joint {k:14s} c0 = {v['c0']:.4f} +- {v['c0_err']:.4f}  chi2/nu = {v['chi2']:.3f}")
for k, v in out["diff"].items():
    print(f"diff {k}: c/C = {v['c_over_C']:+.4f} +- {v['err']:.4f}, d alpha = {v['dalpha']:+.3f}, d beta = {v['dbeta']:+.3f}")
json.dump(out, open("history_fits.json", "w"), indent=1)
