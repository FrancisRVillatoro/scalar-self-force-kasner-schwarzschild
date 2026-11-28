r"""
Fast (numba) evaluation of the retarded Kasner mode at T = 1.

Same mathematics as kasner_core.KasnerModes.phi0, but the ODE
    chi_ss = -2 chi_s - (1 + A e^{a s} + B e^{b s}) chi + 4 pi,   phi = e^s chi,
is integrated from the adiabatic start s0 down to s = 0 with a numba port of
the DOP853 scheme (coefficients and error estimator taken from SciPy), and
the starting point / initial data are computed in batches.

Initial data: trunc = "optimal" (default, used for the family p2 = p3 and the vacuum circle of the article) cuts
the adiabatic series where |G[n]| first grows; trunc = "all" sums the N_ic + 1 terms (the rule of
kasner_convergence/d3_lib.py, used for the Schwarzschild value).  The default can be changed with the
environment variable KASNER_TRUNC.
"""
import os
import numpy as np
import numba as nb
from math import pi
from scipy.integrate._ivp import dop853_coefficients as _d
from kasner_core import adiabatic_GH

_NS = _d.N_STAGES
_A = np.ascontiguousarray(_d.A[:_NS, :_NS])
_B = np.ascontiguousarray(_d.B)
_C = np.ascontiguousarray(_d.C[:_NS])
_E3 = np.ascontiguousarray(_d.E3)
_E5 = np.ascontiguousarray(_d.E5)

@nb.njit(cache=True)
def _rhs(s, y0, y1, A, B, a, b):
    O2 = A * np.exp(a * s) + B * np.exp(b * s)
    return y1, -2.0 * y1 - (1.0 + O2) * y0 + 4.0 * np.pi

@nb.njit(cache=True)
def _integrate(s0, y0, y1, A, B, a, b, rtol, atol, Am, Bv, Cv, E3, E5):
    """DOP853 from s0 down to 0. Returns chi(0), chi_s(0), nsteps, nrejected."""
    ns = 12
    K0 = np.zeros(ns + 1); K1 = np.zeros(ns + 1)
    t = s0
    tf = 0.0
    direction = -1.0
    f0, f1 = _rhs(t, y0, y1, A, B, a, b)
    # initial step: oscillation-limited
    O = np.sqrt(A * np.exp(a * t) + B * np.exp(b * t) + 1.0)
    h = min(0.01, 0.05 / O)
    nsteps = 0; nrej = 0
    while (t - tf) > 1e-15:
        if h > (t - tf):
            h = t - tf
        hs = direction * h
        K0[0] = f0; K1[0] = f1
        for st in range(1, ns):
            dy0 = 0.0; dy1 = 0.0
            for j in range(st):
                dy0 += Am[st, j] * K0[j]
                dy1 += Am[st, j] * K1[j]
            k0, k1 = _rhs(t + Cv[st] * hs, y0 + hs * dy0, y1 + hs * dy1, A, B, a, b)
            K0[st] = k0; K1[st] = k1
        n0 = 0.0; n1 = 0.0
        for j in range(ns):
            n0 += Bv[j] * K0[j]
            n1 += Bv[j] * K1[j]
        yn0 = y0 + hs * n0; yn1 = y1 + hs * n1
        fn0, fn1 = _rhs(t + hs, yn0, yn1, A, B, a, b)
        K0[ns] = fn0; K1[ns] = fn1
        sc0 = atol + rtol * max(abs(y0), abs(yn0))
        sc1 = atol + rtol * max(abs(y1), abs(yn1))
        e50 = 0.0; e51 = 0.0; e30 = 0.0; e31 = 0.0
        for j in range(ns + 1):
            e50 += E5[j] * K0[j]; e51 += E5[j] * K1[j]
            e30 += E3[j] * K0[j]; e31 += E3[j] * K1[j]
        e50 /= sc0; e51 /= sc1; e30 /= sc0; e31 /= sc1
        e5n2 = e50 * e50 + e51 * e51
        e3n2 = e30 * e30 + e31 * e31
        if e5n2 == 0.0 and e3n2 == 0.0:
            err = 0.0
        else:
            err = h * e5n2 / np.sqrt((e5n2 + 0.01 * e3n2) * 2.0)
        if err < 1.0:
            t = t + hs
            y0 = yn0; y1 = yn1; f0 = fn0; f1 = fn1
            nsteps += 1
            if err == 0.0:
                fac = 10.0
            else:
                fac = min(10.0, 0.9 * err ** (-1.0 / 8.0))
            h = h * fac
        else:
            nrej += 1
            h = h * max(0.2, 0.9 * err ** (-1.0 / 8.0))
        if nsteps + nrej > 5000000:
            break
    return y0, y1, nsteps, nrej

@nb.njit(cache=True)
def _start_point(A, B, a, b, Omega_start):
    O2 = Omega_start * Omega_start
    if A + B >= O2:
        return 0.0
    lo = 0.0; hi = 1.0
    while A * np.exp(a * hi) + B * np.exp(b * hi) < O2:
        hi *= 2.0
    for it in range(200):
        mid = 0.5 * (lo + hi)
        if A * np.exp(a * mid) + B * np.exp(b * mid) < O2:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)

@nb.njit(cache=True, parallel=True)
def _batch(s0, ic0, ic1, A, B, a, b, rtol, atol, Am, Bv, Cv, E3, E5, out, steps):
    for i in nb.prange(s0.shape[0]):
        if s0[i] == 0.0:
            out[i] = ic0[i]
            steps[i] = 0
        else:
            y0, y1, nst, nrj = _integrate(s0[i], ic0[i], ic1[i], A[i], B[i], a, b,
                                          rtol, atol, Am, Bv, Cv, E3, E5)
            out[i] = y0
            steps[i] = nst

def batch_phi(A, B, p1, p2, Omega_start=150.0, N_ic=8, rtol=1e-12, atol=1e-300, trunc=None):
    """phi_k(T=1) for arrays A = k_z^2, B = k_perp^2 (q = 1)."""
    A = np.ascontiguousarray(np.asarray(A, dtype=float).ravel())
    B = np.ascontiguousarray(np.asarray(B, dtype=float).ravel())
    a = 2.0 * (1.0 - p1); b = 2.0 * (1.0 - p2)
    n = A.size
    s0 = np.empty(n)
    for i in range(n):
        s0[i] = _start_point(A[i], B[i], a, b, Omega_start)
    Ap = A * np.exp(a * s0); Bp = B * np.exp(b * s0)
    G, H = adiabatic_GH(Ap, Bp, a, b, N_ic)
    if trunc is None:
        trunc = os.environ.get("KASNER_TRUNC", "optimal")
    if trunc == "optimal":
        # optimal truncation per point
        absG = np.abs(G)
        keep = np.ones_like(G, dtype=bool)
        for k in range(1, N_ic + 1):
            keep[k] = keep[k - 1] & (absG[k] <= absG[k - 1])
    elif trunc == "all":
        keep = np.ones_like(G, dtype=bool)
        env = np.abs(G) + np.abs(H) / np.sqrt(Ap + Bp)
        if np.any(env[-1] > 1e-14 * env[0]):
            raise RuntimeError("adiabatic initial data not converged: raise Omega_start or N_ic")
    else:
        raise ValueError("trunc must be 'optimal' or 'all'")
    phi_s0 = np.sum(np.where(keep, G, 0.0), axis=0)
    dphi_s0 = np.sum(np.where(keep, H, 0.0), axis=0)
    # chi = e^{-s} phi  (the series is for unit source scale e^{s0} -> chi(s0) = series)
    ic0 = phi_s0.copy()
    ic1 = dphi_s0 - phi_s0
    out = np.empty(n); steps = np.empty(n, dtype=np.int64)
    _batch(s0, ic0, ic1, A, B, a, b, rtol, atol, _A, _B, _C, _E3, _E5, out, steps)
    return out, s0, steps
