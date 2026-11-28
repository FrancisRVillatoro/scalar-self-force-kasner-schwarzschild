r"""
Runs H1 to H3: regularised field Phi^R along the interior E = 1 infall
(M = q = 1) and comparison with the Kasner prediction Phi^R ~ C q / tau_s.

Mode sum.  On the sphere through the particle, r Phi^S(gamma) has the local
expansion  q / (2 sin(gamma/2)) + d1 * 2 sin(gamma/2) + O(gamma^3)  with the
analytic coefficient  d1 = -q M / (2 r)  (tidal term -(q/6) E_kl x^k x^l / s,
E_perp = M/r^3, plus the chord and time-offset corrections of the sphere point;
Appendix C of the article).  Hence
    psi_l - q = d1 B1_l + sum_{k>=3, odd} d_k B^(k)_l + (regular part),
with B^(k)_l the Legendre coefficients of (2 - 2 cos gamma)^{k/2} (zero-sum).
S(r) = r Phi^R = sum_l [psi_l - q - d1 B1_l] - tail of the fitted k >= 3 families.

For a set of runs with the same (r0, switch) and different N:
  * per-mode Richardson extrapolation (p = 2) with the two finest grids;
  * tail fit with the families k = 3 (and 5) on l in [c r/tau_s, Lmax];
  * uncertainty = spread over (c, Lmax, nfam)  (+)  change under the
    alternative extrapolation that uses the coarsest grid;
  * fits Phi^R = C'/tau_s + beta (+ alpha ln tau_s) (+ D tau_s^{-1/3}).
Usage: python3 final_analysis.py "schw_r01_rmin0.002_N{N}_L500_sw0.4.npz" 3000,4500,6000
"""
import sys
import numpy as np
from schw_io import load, on_common_grid
from analyze_schw import zero_sum_basis

C_KASNER = -1.0117980e-3
C_KASNER_ERR = 2e-9

def tau_of_r(r):
    return np.sqrt(2.0) / 3.0 * np.asarray(r)**1.5

class TailFitter:
    """zero-sum families B^(1), B^(3), B^(5), ... up to l = Lall."""
    def __init__(self, Lall, nk=4):
        self.B = np.array([zero_sum_basis(Lall, (2 * k - 1) / 2) for k in range(1, nk + 1)]).T

    def S_fixed_d1(self, dpsi, r, lfit, Lmax, nfam, q=1.0, M=1.0):
        """subtract d1 = -qM/(2r) exactly; fit nfam families k = 3, 5, ... on [lfit, Lmax]."""
        y = (dpsi - (-q * M / (2.0 * r)) * self.B[:, 0])[:Lmax + 1]
        if nfam == 0:
            return y.sum()
        Bm = self.B[:Lmax + 1, 1:1 + nfam]
        sel = slice(lfit, Lmax + 1)
        sc = np.abs(Bm[sel]).max(axis=0)
        c, *_ = np.linalg.lstsq(Bm[sel] / sc, y[sel], rcond=None)
        return y.sum() - Bm.sum(axis=0) @ (c / sc)

    def d1_free(self, dpsi, lfit, Lmax, nfam_total=3):
        """fit d1 together with the next families (validation of the analytic d1)."""
        Bm = self.B[:Lmax + 1, :nfam_total]
        sel = slice(lfit, Lmax + 1)
        sc = np.abs(Bm[sel]).max(axis=0)
        c, *_ = np.linalg.lstsq(Bm[sel] / sc, dpsi[:Lmax + 1][sel], rcond=None)
        return (c / sc)[0]

def load_runs(pattern, Ns, rgrid):
    P = {}
    for N in Ns:
        r, psi, ells = load(pattern.format(N=N))
        P[N] = on_common_grid(r, psi, rgrid)
    return P, int(ells[-1])

def analyse(pattern, Ns, rgrid, cs=(2.0, 2.5, 3.0, 3.5, 4.0), Lmaxs=(250, 300, 350), nfams=(1, 2), q=1.0):
    P, Lall = load_runs(pattern, Ns, rgrid)
    N1, N2, N3 = Ns[-3], Ns[-2], Ns[-1]
    Pbest = P[N3] + (P[N3] - P[N2]) / ((N3 / N2)**2 - 1)
    Palt = P[N3] + (P[N3] - P[N1]) / ((N3 / N1)**2 - 1)
    tf = TailFitter(Lall)
    taus = tau_of_r(rgrid)
    keys = ("S", "dS_fit", "dS_num", "S_N1", "S_N2", "S_N3", "S_psum", "d1_ratio")
    out = {k: [] for k in keys}
    for k, rr in enumerate(rgrid):
        x = rr / taus[k]
        vals, valsA, valsR = [], [], []
        for c in cs:
            lfit = int(np.ceil(c * x))
            for Lm in Lmaxs:
                if Lm > Lall or Lm - lfit < 60:
                    continue
                for nf in nfams:
                    vals.append(tf.S_fixed_d1(Pbest[:, k] - q, rr, lfit, Lm, nf))
                    valsA.append(tf.S_fixed_d1(Palt[:, k] - q, rr, lfit, Lm, nf))
                    valsR.append(tf.S_fixed_d1(P[N3][:, k] - q, rr, lfit, Lm, nf))
        vals, valsA, valsR = map(np.array, (vals, valsA, valsR))
        for lab, NN in (("S_N1", N1), ("S_N2", N2)):
            vv = []
            for c in cs:
                lf = int(np.ceil(c * x))
                for Lm in Lmaxs:
                    if Lm > Lall or Lm - lf < 60:
                        continue
                    for nf in nfams:
                        vv.append(tf.S_fixed_d1(P[NN][:, k] - q, rr, lf, Lm, nf))
            out[lab].append(np.median(vv))
        out["S"].append(np.median(vals))
        out["dS_fit"].append(0.5 * (vals.max() - vals.min()))
        out["dS_num"].append(np.median(np.abs(vals - valsA)))
        out["S_N3"].append(np.median(valsR))
        out["S_psum"].append(tf.S_fixed_d1(Pbest[:, k] - q, rr, 0, min(300, Lall), 0))
        lfit = int(np.ceil(3.0 * x))
        out["d1_ratio"].append(tf.d1_free(Pbest[:, k] - q, lfit, min(300, Lall), 3) / (-q / (2 * rr)))
    out = {k: np.array(v) for k, v in out.items()}
    out["r"] = rgrid; out["tau"] = taus
    # observed convergence order of S from the three raw resolutions
    ratio = (out["S_N1"] - out["S_N2"]) / (out["S_N2"] - out["S_N3"])
    ps = np.linspace(0.5, 5.0, 4501)
    model = (N1**-ps - N2**-ps) / (N2**-ps - N3**-ps)
    out["p_obs"] = np.array([ps[np.argmin(np.abs(model - v))] if np.isfinite(v) else np.nan for v in ratio])
    out["Ns"] = np.array([N1, N2, N3])
    for NN in (N1, N2, N3):
        out[f"psi_on_grid_N{NN}"] = P[NN]          # compact copy: psi_l on rgrid, enough to redo the analysis
    out["PhiR"] = out["S"] / rgrid
    out["dPhiR"] = np.hypot(out["dS_fit"], out["dS_num"]) / rgrid
    return out

def design(t, model):
    cols = [1.0 / t, np.ones_like(t)]
    if "ln" in model:
        cols.append(np.log(t))
    if "pow" in model:
        cols.append(t**(-1.0 / 3.0))
    return np.array(cols).T

def wls(A, y, sig):
    w = 1.0 / sig
    Aw = A * w[:, None]; yw = y * w
    coef, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    cov = np.linalg.inv(Aw.T @ Aw)
    res = yw - Aw @ coef
    dof = max(len(y) - A.shape[1], 1)
    chi2 = float(res @ res) / dof
    return coef, np.sqrt(np.diag(cov)), chi2

def fit_model(out, r_lo, r_hi, model="ln"):
    sel = (out["r"] >= r_lo) & (out["r"] <= r_hi)
    t = out["tau"][sel]
    coef, err, chi2 = wls(design(t, model), out["PhiR"][sel], out["dPhiR"][sel])
    return coef, err, chi2, int(sel.sum())

def joint_fit(outs, r_lo, r_hi, model="ln"):
    """common C', separate history parameters per run."""
    rows, ys, ss = [], [], []
    nh = design(np.array([1.0]), model).shape[1] - 1
    for i, o in enumerate(outs):
        sel = (o["r"] >= r_lo) & (o["r"] <= r_hi)
        A = design(o["tau"][sel], model)
        block = np.zeros((A.shape[0], 1 + nh * len(outs)))
        block[:, 0] = A[:, 0]
        block[:, 1 + nh * i:1 + nh * (i + 1)] = A[:, 1:]
        rows.append(block); ys.append(o["PhiR"][sel]); ss.append(o["dPhiR"][sel])
    return wls(np.vstack(rows), np.concatenate(ys), np.concatenate(ss))

def report(out, label=""):
    print(f"== {label}")
    print(f"{'r':>8} {'tau_s':>9} {'r/tau':>6} {'S':>11} {'dS_fit':>8} {'dS_num':>8} {'S_N3':>11} {'S_psum300':>11} "
          f"{'d1/d1an':>7} {'p_obs':>5} {'PhiR':>9} {'dPhiR':>7} {'C/tau':>9} {'tauPhiR/C':>9}")
    for k in range(out["r"].size):
        print(f"{out['r'][k]:8.5f} {out['tau'][k]:9.3e} {out['r'][k]/out['tau'][k]:6.1f} {out['S'][k]:+11.6f} "
              f"{out['dS_fit'][k]:8.1e} {out['dS_num'][k]:8.1e} {out['S_N3'][k]:+11.6f} {out['S_psum'][k]:+11.6f} "
              f"{out['d1_ratio'][k]:7.4f} {out['p_obs'][k]:5.2f} {out['PhiR'][k]:+9.4f} {out['dPhiR'][k]:7.3f} {C_KASNER/out['tau'][k]:+9.4f} "
              f"{out['tau'][k]*out['PhiR'][k]/C_KASNER:9.4f}")
    for (rlo, rhi) in [(0.0022, 0.008), (0.0022, 0.012), (0.0022, 0.016), (0.003, 0.016)]:
        for model in ("const", "ln", "ln+pow"):
            coef, err, chi2, n = fit_model(out, rlo, rhi, model)
            extra = "".join(f" p{j}={coef[j]:+.3f}±{err[j]:.3f}" for j in range(2, len(coef)))
            print(f"fit r in [{rlo},{rhi}] {model:7s} n={n:2d}: C'/C = {coef[0]/C_KASNER:.4f} ± {err[0]/abs(C_KASNER):.4f}"
                  f"  beta={coef[1]:+.3f}±{err[1]:.3f}{extra}  chi2/dof={chi2:.2f}")

RGRID = np.exp(np.linspace(np.log(0.0022), np.log(0.016), 24))

if __name__ == "__main__":
    pattern = sys.argv[1]
    Ns = [int(v) for v in sys.argv[2].split(",")]
    out = analyse(pattern, Ns, RGRID)
    report(out, pattern)
    np.savez(pattern.replace("N{N}", "NALL").replace(".npz", "_final.npz"), **out)
