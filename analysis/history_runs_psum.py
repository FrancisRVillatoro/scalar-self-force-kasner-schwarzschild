"""Re-analysis of the three E = 1 runs switched on inside the horizon (A, B, C) with the same
summation rule used for the plunge: partial sum of psi_l - q - d1 B1_l up to L* = 8 r/tau_s,
error = half-range over L* = 6, 8, 10 r/tau_s (+) mesh error (difference between the two
Richardson extrapolations, finest pair and finest-coarsest pair).
Fits Phi^R = C'/tau_s + alpha ln tau_s + beta per history and jointly (common C')."""
import json, os, sys
import numpy as np
HIST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "histories")
sys.path.insert(0, HIST)
from analyze_schw import zero_sum_basis

C_K = -1.011797494e-3
RUNS = [("A", os.path.join(HIST, "schw_r01_rmin0.002_NALL_L500_sw0.4_final.npz")),
        ("B", os.path.join(HIST, "schw_r00.5_rmin0.002_NALL_L400_sw0.15_final.npz")),
        ("C", os.path.join(HIST, "schw_r01_rmin0.002_NALL_L500_sw0.1_final.npz"))]

def partial_sum_est(y, rt, Lmax):
    """same rule as the plunge analysis (interior_analysis.py): partial sums to L* = c rt, c = 6, 8, 10,
    geometric extrapolation of the block increments when L* exceeds the last mode."""
    S = np.cumsum(y[:Lmax + 1])
    w = max(1, int(round(rt)))
    vals, tails = [], []
    for c in (6.0, 8.0, 10.0):
        Ls = int(round(c * rt))
        if Ls <= Lmax:
            vals.append(S[Ls]); tails.append(0.0)
            continue
        d1, d0 = S[Lmax] - S[Lmax - w], S[Lmax - w] - S[Lmax - 2 * w]
        rho = d1 / d0 if d0 != 0 else 0.0
        if 0.0 < rho < 0.9:
            tail = d1 * rho / (1.0 - rho)
        else:
            tail = abs(d1); vals.append(S[Lmax]); tails.append(tail); continue
        vals.append(S[Lmax] + tail); tails.append(abs(tail))
    vals = np.array(vals)
    return vals[1], 0.5 * np.ptp(vals) + max(tails), max(tails)

def analyse(f):
    d = np.load(f)
    r, tau, Ns = d["r"], d["tau"], d["Ns"]
    N1, N2, N3 = Ns
    P1, P2, P3 = (d[f"psi_on_grid_N{N}"] for N in Ns)
    Pb = P3 + (P3 - P2) / ((N3 / N2)**2 - 1)
    Pa = P3 + (P3 - P1) / ((N3 / N1)**2 - 1)
    Lall = P3.shape[0] - 1
    B1 = zero_sum_basis(Lall, 0.5)
    S, eS, Strunc, Smesh = [], [], [], []
    for k, rr in enumerate(r):
        x = rr / tau[k]
        d1 = -1.0 / (2 * rr)
        yb = Pb[:, k] - 1.0 - d1 * B1
        ya = Pa[:, k] - 1.0 - d1 * B1
        s, tr, _ = partial_sum_est(yb, x, Lall)
        sa, _, _ = partial_sum_est(ya, x, Lall)
        me = abs(s - sa)
        S.append(s); Strunc.append(tr); Smesh.append(me); eS.append(np.hypot(tr, me))
    S, eS = np.array(S), np.array(eS)
    return dict(r=r, tau=tau, PhiR=S / r, dPhiR=eS / r, trunc=np.array(Strunc) / r, mesh=np.array(Smesh) / r,
                PhiR_tailfit=d["PhiR"], dPhiR_tailfit=d["dPhiR"], Lall=Lall)

def wls(A, y, s):
    w = 1 / s; Aw = A * w[:, None]; yw = y * w
    c, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    cov = np.linalg.inv(Aw.T @ Aw); res = yw - Aw @ c
    return c, np.sqrt(np.diag(cov)), float(res @ res) / max(len(y) - A.shape[1], 1)

def design(t, model):
    cols = [1 / t, np.ones_like(t)]
    if model in ("ln", "ln+pow"): cols.append(np.log(t))
    if model == "ln+pow": cols.append(t**(-1 / 3))
    return np.array(cols).T

out = {}
for lab, f in RUNS:
    out[lab] = analyse(f)
print("per-point comparison tau Phi^R / C (partial sums vs tail fit):")
for lab in out:
    o = out[lab]
    for k in (0, 6, 12, 18, 23):
        print(f"{lab} r={o['r'][k]:.5f} psum {o['tau'][k]*o['PhiR'][k]/C_K:.4f}+-{o['tau'][k]*o['dPhiR'][k]/abs(C_K):.4f}"
              f" (trunc {o['tau'][k]*o['trunc'][k]/abs(C_K):.4f}, mesh {o['tau'][k]*o['mesh'][k]/abs(C_K):.4f})"
              f"  tailfit {o['tau'][k]*o['PhiR_tailfit'][k]/C_K:.4f}+-{o['tau'][k]*o['dPhiR_tailfit'][k]/abs(C_K):.4f}")
res = {"per_history": {}, "joint": {}}
for win in [(0.0022, 0.016), (0.0022, 0.012), (0.003, 0.016), (0.0022, 0.008)]:
    for model in ("ln", "const"):
        for lab, o in out.items():
            m = (o["r"] >= win[0]) & (o["r"] <= win[1])
            c, e, chi2 = wls(design(o["tau"][m], model), o["PhiR"][m], o["dPhiR"][m])
            res["per_history"][f"{lab}_{win}_{model}"] = dict(Cratio=c[0] / C_K, err=e[0] / abs(C_K), chi2=chi2,
                                                              alpha=(c[2] if model == "ln" else None),
                                                              alpha_err=(e[2] if model == "ln" else None), beta=c[1], beta_err=e[1])
        # joint
        nh = 2 if model == "ln" else 1
        rows, ys, ss = [], [], []
        for i, (lab, o) in enumerate(out.items()):
            m = (o["r"] >= win[0]) & (o["r"] <= win[1])
            A = design(o["tau"][m], model)
            B = np.zeros((A.shape[0], 1 + nh * 3)); B[:, 0] = A[:, 0]; B[:, 1 + nh * i:1 + nh * (i + 1)] = A[:, 1:]
            rows.append(B); ys.append(o["PhiR"][m]); ss.append(o["dPhiR"][m])
        c, e, chi2 = wls(np.vstack(rows), np.concatenate(ys), np.concatenate(ss))
        res["joint"][f"{win}_{model}"] = dict(Cratio=c[0] / C_K, err=e[0] / abs(C_K), chi2=chi2)
for k, v in res["joint"].items():
    print("joint", k, f"C'/C = {v['Cratio']:.4f} +- {v['err']:.4f}  chi2/nu = {v['chi2']:.3f}")
for k, v in res["per_history"].items():
    if "(0.0022, 0.016)" in k:
        print("hist", k, f"C'/C = {v['Cratio']:.4f} +- {v['err']:.4f} chi2 {v['chi2']:.3f} alpha {v['alpha']} beta {v['beta']:.3f}")
# differences between histories
for (a, b) in (("A", "B"), ("A", "C"), ("B", "C")):
    oa, ob = out[a], out[b]
    m = (oa["r"] >= 0.0022) & (oa["r"] <= 0.016)
    y = oa["PhiR"][m] - ob["PhiR"][m]; s = np.hypot(oa["dPhiR"][m], ob["dPhiR"][m])
    c, e, chi2 = wls(design(oa["tau"][m], "ln"), y, s)
    print(f"diff {a}-{b}: c/C = {c[0]/C_K:+.4f} +- {e[0]/abs(C_K):.4f}")
    res[f"diff_{a}{b}"] = dict(c=c[0] / C_K, err=e[0] / abs(C_K))
json.dump({"runs": {lab: {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in o.items()} for lab, o in out.items()},
           "fits": res}, open("history_runs_psum.json", "w"), indent=1, default=str)
