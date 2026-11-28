r"""
Post-processing of plunge runs: one-sided gradients of every mode at chosen points of the worldline,
self-force modes, mode-sum regularisation and tail fits.  M = q = 1 unless stated.

Notation (offsets a = 4 - Uh, b = v_end - v):  ds^2 = -Omega^2 da db + r^2 dOmega^2,
Omega^2 = (2/r) exp(-b/4 - r/2).  Covariant components on the worldline:
    u_a = (Omega^2/2) u^v,  u_b = (Omega^2/2) u^Uh,
    e_a = (Omega^2/2) u^v,  e_b = -(Omega^2/2) u^Uh     (unit normal pointing to the 'plus' side),
    d_a r = exp(-b/4 - r/2)/r,   d_b r = -f/2.
Plus side = larger a at fixed b = smaller b at fixed a (the r > r_p side outside the horizon).
Exact jump of every mode:  f^+_x - f^-_x = -(2l+1)(q^2/r^2) e_x.
Regularisation parameters (Barack 2000; Barack and Burko 2000), covariant form
    B_x = -(q^2/(2 r^2)) (d_x r - u_x rdot),       C = D = 0,
so that  f^R_x = sum_l [ (f^+_x + f^-_x)/2 - B_x ].
"""
import numpy as np
from scipy.interpolate import CubicSpline
import plunge as P


class Kin:
    """kinematics of the worldline at parameters eta."""

    def __init__(self, tr, eta):
        self.eta = np.atleast_1d(np.asarray(eta, float))
        self.r = tr.r(self.eta); self.b = tr.b(self.eta); self.a = tr.a(self.eta)
        self.uv, self.uU, self.rdot, self.Om2 = tr.velocities(self.eta)
        self.f = 1.0 - 2.0 / self.r
        self.tau_s = tr.tau_s(self.eta)
        self.E = tr.E
        O = self.Om2 / 2.0
        self.u_cov = np.array([O * self.uv, O * self.uU])             # (a, b)
        self.e_cov = np.array([O * self.uv, -O * self.uU])
        self.u_con = np.array([-self.uU, -self.uv])
        self.e_con = np.array([self.uU, -self.uv])
        self.dr = np.array([np.exp(-self.b / 4 - self.r / 2) / self.r, -self.f / 2])
        self.rdot_check = (self.u_con * self.dr).sum(axis=0)

    def B(self, q=1.0):
        return -(q**2 / (2 * self.r**2)) * (self.dr - self.u_cov * self.rdot)

    def F2(self, q=1.0, M=1.0):
        """next regularisation parameter for radial geodesics, projected on u and on e:
        Heffernan, Ottewill & Wardell (2012), scalar case, Eqs. (5.30)-(5.31) with L = 0, entering the modes as
        F[2]/((2l-1)(2l+3)).  P^u = u.F[2] = -(q^2/2r^2) rdot (rdot^2 + 6M/r), P^e = e.F[2] = (q^2/4r^2) E (rdot^2 + 2M/r);
        both are regular at the horizon and are continued inside unchanged (e.dr = E, u.dr = rdot)."""
        rd, r = self.rdot, self.r
        Pu = -(q**2 / (2 * r**2)) * rd * (rd**2 + 6 * M / r)
        Pe = (q**2 / (4 * r**2)) * self.E * (rd**2 + 2 * M / r)
        return Pu, Pe

    def to_tr(self, fa, fb):
        """covariant (a, b) components -> (t, r*) components (exterior only)."""
        fU = -fa; fv = -fb
        fu = (self.a - 4.0) / 4.0 * fU
        return fu + fv, fv - fu


def _spline_eval(x, y, xe):
    ok = np.isfinite(y)
    x, y = x[ok], y[ok]
    o = np.argsort(x)
    x, y = x[o], y[o]
    keep = np.concatenate([[True], np.diff(x) > 0])
    return CubicSpline(x[keep], y[keep])(xe)


def mode_gradients(res, eta_eval, lmax=None):
    """psi_l, one-sided (a, b) derivatives of psi_l at eta_eval.  Returns arrays (L+1, n)."""
    L = int(res["ells"][-1]) if lmax is None else lmax
    eta_l, eta_c = res["eta"], res["ceta"]
    out = {k: np.empty((L + 1, eta_eval.size)) for k in ("psi", "daP", "daM", "dbP", "dbM")}
    for l in range(L + 1):
        x = np.concatenate([eta_l, eta_c])
        y = np.concatenate([0.5 * (res["vP"][l] + res["vM"][l]), 0.5 * (res["cP"][l] + res["cM"][l])])
        out["psi"][l] = _spline_eval(x, y, eta_eval)
        out["daP"][l] = _spline_eval(eta_l, res["dP"][l], eta_eval)
        out["daM"][l] = _spline_eval(eta_l, res["dM"][l], eta_eval)
        out["dbP"][l] = _spline_eval(eta_c, res["cdP"][l], eta_eval)
        out["dbM"][l] = _spline_eval(eta_c, res["cdM"][l], eta_eval)
    return out


def force_modes(kin, g, q=1.0):
    """per-mode one-sided covariant forces (a, b) and their average; jump residual."""
    r = kin.r
    psi = g["psi"]
    fP = np.array([q * (g["daP"] / r - psi * kin.dr[0] / r**2), q * (g["dbP"] / r - psi * kin.dr[1] / r**2)])
    fM = np.array([q * (g["daM"] / r - psi * kin.dr[0] / r**2), q * (g["dbM"] / r - psi * kin.dr[1] / r**2)])
    L = psi.shape[0] - 1
    ell = np.arange(L + 1)[:, None]
    jump_exact = -(2 * ell + 1) * (q**2 / r**2) * kin.e_cov[:, None, :]
    favg = 0.5 * (fP + fM)
    return dict(fP=fP, fM=fM, favg=favg, jump_err=(fP - fM) - jump_exact, jump_exact=jump_exact)


def tail_sum(y, lfit, Lmax, nfam, Bfam):
    """sum_{l<=Lmax} y_l with the zero-sum families Bfam[:, :nfam] fitted on [lfit, Lmax] removed
    (equivalently: adds the fitted remainder sum_{l>Lmax})."""
    y = y[:Lmax + 1]
    if nfam == 0:
        return y.sum()
    Bm = Bfam[:Lmax + 1, :nfam]
    sel = slice(lfit, Lmax + 1)
    sc = np.abs(Bm[sel]).max(axis=0)
    c, *_ = np.linalg.lstsq(Bm[sel] / sc, y[sel], rcond=None)
    return y.sum() - Bm.sum(axis=0) @ (c / sc)


def families(L, nk=4):
    return np.array([P.zero_sum_basis(L, (2 * k - 1) / 2) for k in range(1, nk + 1)]).T


def _local_fit(t, Y, te, w, deg, nmin):
    """least-squares polynomial of degree deg in (t - te)/w through the data within |t - te| < w
    (enlarging w until at least nmin points), evaluated at te.  Y has shape (nl, npts)."""
    while True:
        lo = np.searchsorted(t, te - w); hi = np.searchsorted(t, te + w)
        if hi - lo >= nmin or w > 1e3:
            break
        w *= 1.5
    x = (t[lo:hi] - te) / w
    A = np.vander(x, deg + 1)
    ok = np.all(np.isfinite(Y[:, lo:hi]), axis=0)
    c, *_ = np.linalg.lstsq(A[ok], Y[:, lo:hi][:, ok].T, rcond=None)
    return c[-1], hi - lo, w


def smoothed_gradients(res, tr, eta_eval, lmax=None, w_tau=0.25, rel=0.03, deg=3, nmin=12):
    """psi_l and one-sided (a, b) derivatives at eta_eval, from local polynomial fits in proper time
    over a window of half-width min(w_tau, rel * tau_s) (removes the grid-scale jitter of the
    one-sided extraction).  psi and a-derivatives from the v-line crossings, b-derivatives from the
    Uh-line crossings."""
    L = int(res["ells"][-1]) if lmax is None else lmax
    tl = tr.tau(res["eta"]); tc = tr.tau(res["ceta"])
    ol = np.argsort(tl); oc = np.argsort(tc)
    tl, tc = tl[ol], tc[oc]
    psiL = 0.5 * (res["vP"][:L + 1] + res["vM"][:L + 1])[:, ol]
    dP, dM = res["dP"][:L + 1][:, ol], res["dM"][:L + 1][:, ol]
    cdP, cdM = res["cdP"][:L + 1][:, oc], res["cdM"][:L + 1][:, oc]
    te_all = tr.tau(eta_eval); ts_all = tr.tau_s(eta_eval)
    out = {k: np.empty((L + 1, eta_eval.size)) for k in ("psi", "daP", "daM", "dbP", "dbM")}
    info = []
    for k, te in enumerate(te_all):
        w = min(w_tau, rel * ts_all[k])
        out["psi"][:, k], n1, w1 = _local_fit(tl, psiL, te, w, deg, nmin)
        out["daP"][:, k], _, _ = _local_fit(tl, dP, te, w, deg, nmin)
        out["daM"][:, k], _, _ = _local_fit(tl, dM, te, w, deg, nmin)
        out["dbP"][:, k], n2, w2 = _local_fit(tc, cdP, te, w, deg, nmin)
        out["dbM"][:, k], _, _ = _local_fit(tc, cdM, te, w, deg, nmin)
        info.append((n1, w1, n2, w2))
    out["info"] = np.array(info)
    return out
