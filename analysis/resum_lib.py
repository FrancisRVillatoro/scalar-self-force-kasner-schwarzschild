r"""
Shared tools for the analyses of the sums: mode sums of the plunge and of runs H1 to H3 for each
realization of mesh, splice, truncation cut and last mode, and weighted least-squares fits.

Full history (default, class FullHistory): l <= Ls from F60, Ls < l <= 640 from the blocks of D1
  (d1_modes.npz: steps h = 0.375 M/l_max and 2h; 'best' = Richardson, 'fine' = finest step).

Plunge (modes at the 46 interior radii, modes_at_eval_L1_60.npz):
  F  : full history, l <= 60; 'best' = Richardson (h = M/160, M/80), 'fine' = h = M/160
  E, G, C, D : late starts S1, S2, S3, S4 (l <= 400); 'best' = Richardson of the two finest N, 'fine' = finest N
  hybrid: l <= Lsplice from F, Lsplice < l <= Lmax from the late start.
Runs H1, H2, H3 (histories/schw_*_final.npz): psi_l at 24 radii for three N; 'Pb' = Richardson (N2, N3),
  'Pa' = Richardson (N1, N3), 'fine' = N3.
Summation rule (as in interior_analysis.py): field y_l = psi_l - 1 - d1 B1_l; force y_l = projection of
  f^l - B - F[2]/((2l-1)(2l+3)); partial sum up to L* = c r/tau_s; if L* exceeds the last mode, the last
  block of width r/tau_s is continued geometrically (whole geometric series) when 0 < ratio < 0.9.
"""
import json
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "plunge"))
import plunge as P                                    # noqa: E402
from modes import Kin, families                       # noqa: E402

C_K = -1.011797494e-3
KAPPA_K = 7.07096876e-4
EPS_K = 6.2350e-4
PL = os.path.join(ROOT, "plunge") + os.sep
HRUNS = {"H1": os.path.join(ROOT, "histories", "schw_r01_rmin0.002_NALL_L500_sw0.4_final.npz"),
         "H2": os.path.join(ROOT, "histories", "schw_r00.5_rmin0.002_NALL_L400_sw0.15_final.npz"),
         "H3": os.path.join(ROOT, "histories", "schw_r01_rmin0.002_NALL_L500_sw0.1_final.npz")}


def psum_single(y, rt, Lmax, c):
    """partial sum to L* = round(c rt); geometric continuation of the last block when L* > Lmax.
    Returns (value, tail added, flag) with flag = 0 plain, 1 geometric, 2 no clean decay, 3 too few modes."""
    S = np.cumsum(y[:Lmax + 1])
    w = max(1, int(round(rt)))
    Ls = int(round(c * rt))
    if Ls <= Lmax:
        return S[Ls], 0.0, 0
    if Lmax - 2 * w < 3 * rt:
        return np.nan, np.nan, 3
    d1, d0 = S[Lmax] - S[Lmax - w], S[Lmax - w] - S[Lmax - 2 * w]
    rho = d1 / d0 if d0 != 0 else 0.0
    if 0.0 < rho < 0.9:
        tail = d1 * rho / (1.0 - rho)
        return S[Lmax] + tail, tail, 1
    return S[Lmax], 0.0, 2


class Plunge:
    def __init__(self):
        z = np.load(PL + "modes_at_eval_L1_60.npz")
        self.r = z["r"]; self.ts = z["tau_s"]; self.rt = self.r / self.ts
        self.uc, self.ec = z["u_con"], z["e_con"]
        tr = P.FallFromRest(float(z["r0"])); self.E = tr.E
        kin = Kin(tr, tr.eta_of_r(self.r))
        assert np.allclose(kin.tau_s, self.ts)
        self.PU, self.PE = kin.F2()
        self.psiF = {k: z[f"psiF_{k}"] for k in ("best", "fine")}
        self.regF = {k: z[f"regF_{k}"] for k in ("best", "fine")}
        self.psiL = {h: {k: z[f"psi{h}_{k}"] for k in ("best", "fine")} for h in "EGCD"}
        self.regL = {h: {k: z[f"reg{h}_{k}"] for k in ("best", "fine")} for h in "EGCD"}
        self.L = 400
        self.B1 = families(self.L)[:, 0]
        l = np.arange(self.L + 1); self.W2 = (2 * l - 1) * (2 * l + 3)
        self.d1 = (1 - self.E**2) / 8 - 1 / (2 * self.r)
        gv = self.E / np.sqrt(np.maximum(2.0 / self.r - 1.0, 1e-300)); self.v = gv / np.sqrt(1 + gv**2)

    def mode_arrays(self, Fmesh="best", Smesh="best", run="E", Lsplice=60, hybrid=True):
        """psi (L+1, n) and projected force modes yu, ye (L+1, n) with F[2] removed."""
        if hybrid:
            ps = self.psiL[run][Smesh].copy(); rg = self.regL[run][Smesh].copy()
            ps[:Lsplice + 1] = self.psiF[Fmesh][:Lsplice + 1]
            rg[:, :Lsplice + 1] = self.regF[Fmesh][:, :Lsplice + 1]
        else:
            ps = self.psiF[Fmesh]; rg = self.regF[Fmesh]
        n = ps.shape[0]
        yf = (ps - 1.0) - self.d1[None, :] * self.B1[:n, None]
        yu = self.uc[0][None, :] * rg[0] + self.uc[1][None, :] * rg[1] - self.PU[None, :] / self.W2[:n, None]
        ye = self.ec[0][None, :] * rg[0] + self.ec[1][None, :] * rg[1] - self.PE[None, :] / self.W2[:n, None]
        return yf, yu, ye

    def sums(self, c=8.0, Lmax=400, **kw):
        """Phi^R, u.f, e.f at the 46 radii (arrays), and the geometric tails used."""
        hybrid = kw.get("hybrid", True)
        yf, yu, ye = self.mode_arrays(**kw)
        Lm = min(Lmax, yf.shape[0] - 1) if hybrid else 60
        out = np.full((3, self.r.size), np.nan); tails = np.zeros((3, self.r.size)); flags = np.zeros((3, self.r.size), int)
        for k in range(self.r.size):
            for i, y in enumerate((yf, yu, ye)):
                v, t, f = psum_single(y[:, k], self.rt[k], Lm, c)
                out[i, k], tails[i, k], flags[i, k] = v, t, f
        out[0] /= self.r
        tails[0] /= self.r
        return out, tails, flags


def plunge_defaults():
    """default values, errors and source per radius and quantity, as in derived*.py: the full history (F60 and D1)
    when present in interior_results.json, otherwise full-only or hybrid, whichever has the smaller error."""
    res = json.load(open(PL + "interior_results.json"))
    vals = np.zeros((3, 46)); errs = np.zeros((3, 46)); src = np.empty((3, 46), dtype=object)
    for k, p in enumerate(res["points"]):
        for i in range(3):
            q = p.get("full")               # full history (F60 and D1): the default when present
            if q is not None and np.isfinite(q["val"][i]):
                errs[i, k], vals[i, k], src[i, k] = q["err"][i], q["val"][i], "full"
                continue
            cands = []
            for key, w in (("full_only", 1.0), ("hybrid", 1.0001)):
                q = p.get(key)
                if q is not None and np.isfinite(q["val"][i]):
                    cands.append((q["err"][i] * w, q["val"][i], key))
            cands.sort()
            errs[i, k], vals[i, k], src[i, k] = cands[0]
    return vals, errs, src, res


D1_MODES = os.environ.get("D1_MODES", os.path.join(ROOT, "plunge", "d1_modes.npz"))
LD = 640


class FullHistory:
    """modes of the full history at the 46 interior radii of the plunge: F60 for l <= Ls, D1 for Ls < l <= LD."""

    def __init__(self, pl=None):
        self.pl = Plunge() if pl is None else pl
        z = np.load(D1_MODES)
        assert np.allclose(z["R_EVAL"], self.pl.r) and int(z["ells"][0]) == 41 and int(z["ells"][-1]) == LD
        n = self.pl.r.size
        self.meta = json.loads(str(z["tasks"]))
        rich = lambda f, c: f + (f - c) / 3.0
        src = {"best": (rich(z["psi_f"], z["psi_c"]), rich(z["reg_f"], z["reg_c"])), "fine": (z["psi_f"], z["reg_f"]),
               "coarse": (z["psi_c"], z["reg_c"])}
        self.psiD, self.regD = {}, {}
        for mesh, (p, g) in src.items():
            P_ = np.full((LD + 1, n), np.nan); P_[41:] = p
            R_ = np.full((2, LD + 1, n), np.nan); R_[:, 41:] = g
            self.psiD[mesh], self.regD[mesh] = P_, R_
        self.jump = dict(fine=z["jump_f"], coarse=z["jump_c"])
        l = np.arange(LD + 1)
        self.B1 = families(LD)[:, 0]
        self.W2 = (2 * l - 1) * (2 * l + 3)

    def arrays(self, Fm="best", Dm="best", Ls=60):
        ps = self.psiD[Dm].copy(); rg = self.regD[Dm].copy()
        ps[:Ls + 1] = self.pl.psiF[Fm][:Ls + 1]; rg[:, :Ls + 1] = self.pl.regF[Fm][:, :Ls + 1]
        return ps, rg

    def summands(self, ps, rg):
        pl = self.pl; n = ps.shape[0]
        yf = (ps - 1.0) - pl.d1[None, :] * self.B1[:n, None]
        yu = pl.uc[0][None, :] * rg[0] + pl.uc[1][None, :] * rg[1] - pl.PU[None, :] / self.W2[:n, None]
        ye = pl.ec[0][None, :] * rg[0] + pl.ec[1][None, :] * rg[1] - pl.PE[None, :] / self.W2[:n, None]
        return yf, yu, ye

    def mode_arrays(self, Fm="best", Dm="best", Ls=60):
        return self.summands(*self.arrays(Fm, Dm, Ls))

    def sums(self, c=8.0, Lmax=LD, Fm="best", Dm="best", Ls=60):
        """Phi^R, u.f, e.f at the 46 radii, the geometric tails used and the flags of psum_single."""
        ys = self.mode_arrays(Fm, Dm, Ls)
        r, rt = self.pl.r, self.pl.rt
        out = np.full((3, r.size), np.nan); tails = np.zeros((3, r.size)); flags = np.zeros((3, r.size), int)
        for k in range(r.size):
            for i, y in enumerate(ys):
                out[i, k], tails[i, k], flags[i, k] = psum_single(y[:, k], rt[k], Lmax, c)
        out[0] /= r; tails[0] /= r
        return out, tails, flags


class HRun:
    def __init__(self, name):
        d = np.load(HRUNS[name])
        self.name = name
        self.r, self.ts = d["r"], d["tau"]; self.rt = self.r / self.ts
        Ns = d["Ns"]; N1, N2, N3 = Ns
        P1, P2, P3 = (d[f"psi_on_grid_N{N}"] for N in Ns)
        self.psi = {"Pb": P3 + (P3 - P2) / ((N3 / N2)**2 - 1), "Pa": P3 + (P3 - P1) / ((N3 / N1)**2 - 1), "fine": P3}
        self.L = P3.shape[0] - 1
        self.B1 = P.zero_sum_basis(self.L, 0.5)
        self.d1 = -1.0 / (2 * self.r)
        # default values and errors of the partial-sum analysis (history_runs_psum.json); the arrays PhiR and
        # dPhiR stored in the npz files are those of an earlier tail-fit analysis and are not used
        hp = json.load(open(os.path.join(HERE, "history_runs_psum.json")))["runs"][{"H1": "A", "H2": "B", "H3": "C"}[name]]
        assert np.allclose(hp["r"], self.r)
        self.PhiR_default, self.err_default = np.array(hp["PhiR"]), np.array(hp["dPhiR"])

    def sums(self, mesh="Pb", c=8.0, Lmax=None):
        Lm = self.L if Lmax is None else min(Lmax, self.L)
        ps = self.psi[mesh]
        out = np.zeros(self.r.size)
        for k in range(self.r.size):
            y = ps[:, k] - 1.0 - self.d1[k] * self.B1
            out[k] = psum_single(y, self.rt[k], Lm, c)[0]
        return out / self.r


def wls(A, y, s):
    w = 1.0 / s; Aw = A * w[:, None]; yw = y * w
    c, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    cov = np.linalg.inv(Aw.T @ Aw); res = yw - Aw @ c
    return c, np.sqrt(np.diag(cov)), float(res @ res) / max(len(y) - A.shape[1], 1)


# subleading terms of tau Phi/C (and of tau^2 u.f / C, kappa, e.f tau^{5/3}) in tau = tau_s/M
SUB = {"B": lambda t: [t**(2 / 3)],
       "A": lambda t: [t**(2 / 3), t**(4 / 3)],
       "A3": lambda t: [t**(2 / 3), t**(4 / 3), t**2],
       "C": lambda t: [t * np.log(t), t],
       "D": lambda t: [t * np.log(t), t, t**(2 / 3)]}


def fit_intercept(t, y, e, model):
    A = np.array([np.ones_like(t)] + SUB[model](t)).T
    c, ce, chi2 = wls(A, y, e)
    return c[0], ce[0], chi2


def joint_intercept(sets, model):
    """sets: list of (t, y, e); common intercept, separate subleading coefficients."""
    k = len(SUB[model](np.array([1.0])))
    rows, ys, ss = [], [], []
    for i, (t, y, e) in enumerate(sets):
        B = np.zeros((t.size, 1 + k * len(sets))); B[:, 0] = 1.0
        B[:, 1 + k * i:1 + k * (i + 1)] = np.array(SUB[model](t)).T
        rows.append(B); ys.append(y); ss.append(e)
    c, ce, chi2 = wls(np.vstack(rows), np.concatenate(ys), np.concatenate(ss))
    return c[0], ce[0], chi2
