r"""
Universal coefficient C for a comoving scalar charge in a general Kasner-like metric
    ds^2 = -dT^2 + sum_i T^{2 p_i} dx_i^2,   p_1 + p_2 + p_3 = 1,
Phi^R = C q / T.  Mode equation (s = ln T, q = 1, wave vector k):
    phi_ss + Omega^2 phi = 4 pi e^s,   Omega^2 = sum_i k_i^2 e^{a_i s},  a_i = 2(1 - p_i),
retarded solution = adiabatic as s -> +infinity.  With k = kappa n (|n| = 1, octant),
    C = (1/pi^3) \int_{octant} dS_n I(n),   I(n) = \int_0^\infty kappa^2 [phi(0) - 4 pi/kappa^2] d kappa.
Angular coordinates: polar axis along the axis m with the largest p (where I(n) is singular
when p_m > 2/3), w = n_m = cos(theta) in [0,1), azimuth phi in [0, pi/2]; dS = dw dphi.
  * w in [0, 1/2]:  w = (1/2) v^4            (clusters at the equatorial plane n_m = 0)
  * w in [1/2, 1):  1 - w = (1/2) e^{-y}      (clusters at the pole), y <= ymax, + power-law remainder
  * phi in [0, pi/4] and [pi/4, pi/2]: phi = (pi/4) v^4 and pi/2 - (pi/4) v^4 (clusters at both edges)
kappa: composite Gauss-Legendre in ln kappa on [kmin, kc], IR tail -4 pi kmin, UV tail from the
adiabatic series (optimal truncation).  Mode solver: numba DOP853 (as fastmodes.py), three terms.
Initial data of the modes: trunc = "optimal" (default, used in the article) or "all", as in fastmodes.py
(environment variable KASNER_TRUNC).
"""
import os
import time
import numpy as np
import numba as nb
from math import pi, factorial
from scipy.integrate._ivp import dop853_coefficients as _d
from kasner_core import _series_mul, _series_inv, _series_d2
from compute_C import composite_gl

_NS = _d.N_STAGES
_A = np.ascontiguousarray(_d.A[:_NS, :_NS])
_B = np.ascontiguousarray(_d.B)
_C = np.ascontiguousarray(_d.C[:_NS])
_E3 = np.ascontiguousarray(_d.E3)
_E5 = np.ascontiguousarray(_d.E5)

def adiabatic_GH3(A1, A2, A3, a1, a2, a3, N):
    """value / s-derivative at s = 0 of the adiabatic terms for Omega^2 = sum_i A_i e^{a_i s}."""
    A1, A2, A3 = np.broadcast_arrays(np.asarray(A1, float), np.asarray(A2, float), np.asarray(A3, float))
    K = 2 * N + 1
    shape = (K + 1,) + A1.shape
    W = np.zeros(shape); E = np.zeros(shape)
    for k in range(K + 1):
        f = factorial(k)
        W[k] = (A1 * a1**k + A2 * a2**k + A3 * a3**k) / f
        E[k] = 1.0 / f
    R = _series_inv(W)
    ph = 4 * pi * _series_mul(E, R)
    G = np.zeros((N + 1,) + A1.shape); H = np.zeros((N + 1,) + A1.shape)
    for n in range(N + 1):
        G[n] = ph[0]; H[n] = ph[1]
        if n < N:
            ph = -_series_mul(_series_d2(ph), R)
    return G, H

@nb.njit(cache=True)
def _rhs3(s, y0, y1, A1, A2, A3, a1, a2, a3):
    O2 = A1 * np.exp(a1 * s) + A2 * np.exp(a2 * s) + A3 * np.exp(a3 * s)
    return y1, -2.0 * y1 - (1.0 + O2) * y0 + 4.0 * np.pi

@nb.njit(cache=True)
def _integrate3(s0, y0, y1, A1, A2, A3, a1, a2, a3, rtol, atol, Am, Bv, Cv, E3, E5):
    ns = 12
    K0 = np.zeros(ns + 1); K1 = np.zeros(ns + 1)
    t = s0; tf = 0.0; direction = -1.0
    f0, f1 = _rhs3(t, y0, y1, A1, A2, A3, a1, a2, a3)
    O = np.sqrt(A1 * np.exp(a1 * t) + A2 * np.exp(a2 * t) + A3 * np.exp(a3 * t) + 1.0)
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
            k0, k1 = _rhs3(t + Cv[st] * hs, y0 + hs * dy0, y1 + hs * dy1, A1, A2, A3, a1, a2, a3)
            K0[st] = k0; K1[st] = k1
        n0 = 0.0; n1 = 0.0
        for j in range(ns):
            n0 += Bv[j] * K0[j]
            n1 += Bv[j] * K1[j]
        yn0 = y0 + hs * n0; yn1 = y1 + hs * n1
        fn0, fn1 = _rhs3(t + hs, yn0, yn1, A1, A2, A3, a1, a2, a3)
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
            nsteps = -1
            break
    return y0, y1, nsteps, nrej

@nb.njit(cache=True)
def _start_point3(A1, A2, A3, a1, a2, a3, Omega_start):
    O2 = Omega_start * Omega_start
    if A1 + A2 + A3 >= O2:
        return 0.0
    lo = 0.0; hi = 1.0
    while A1 * np.exp(a1 * hi) + A2 * np.exp(a2 * hi) + A3 * np.exp(a3 * hi) < O2:
        hi *= 2.0
    for it in range(200):
        mid = 0.5 * (lo + hi)
        if A1 * np.exp(a1 * mid) + A2 * np.exp(a2 * mid) + A3 * np.exp(a3 * mid) < O2:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)

@nb.njit(cache=True, parallel=True)
def _start_batch(A1, A2, A3, a1, a2, a3, Omega_start, out):
    for i in nb.prange(A1.shape[0]):
        out[i] = _start_point3(A1[i], A2[i], A3[i], a1, a2, a3, Omega_start)

@nb.njit(cache=True, parallel=True)
def _batch3(s0, ic0, ic1, A1, A2, A3, a1, a2, a3, rtol, atol, Am, Bv, Cv, E3, E5, out, steps):
    for i in nb.prange(s0.shape[0]):
        if s0[i] == 0.0:
            out[i] = ic0[i]
            steps[i] = 0
        else:
            y0, y1, nst, nrj = _integrate3(s0[i], ic0[i], ic1[i], A1[i], A2[i], A3[i], a1, a2, a3,
                                           rtol, atol, Am, Bv, Cv, E3, E5)
            out[i] = y0
            steps[i] = nst

def batch_phi3(A1, A2, A3, p, Omega_start=150.0, N_ic=8, rtol=1e-12, atol=1e-300, trunc=None):
    """phi_k(T=1) for arrays A_i = k_i^2 and exponents p = (p1, p2, p3)."""
    A1, A2, A3 = (np.ascontiguousarray(np.asarray(x, float).ravel()) for x in (A1, A2, A3))
    a1, a2, a3 = (2.0 * (1.0 - pi_) for pi_ in p)
    n = A1.size
    s0 = np.empty(n)
    _start_batch(A1, A2, A3, a1, a2, a3, Omega_start, s0)
    X1, X2, X3 = A1 * np.exp(a1 * s0), A2 * np.exp(a2 * s0), A3 * np.exp(a3 * s0)
    G, H = adiabatic_GH3(X1, X2, X3, a1, a2, a3, N_ic)
    if trunc is None:
        trunc = os.environ.get("KASNER_TRUNC", "optimal")
    if trunc == "optimal":
        absG = np.abs(G)
        keep = np.ones_like(G, dtype=bool)
        for k in range(1, N_ic + 1):
            keep[k] = keep[k - 1] & (absG[k] <= absG[k - 1])
    elif trunc == "all":
        keep = np.ones_like(G, dtype=bool)
        env = np.abs(G) + np.abs(H) / np.sqrt(X1 + X2 + X3)
        if np.any(env[-1] > 1e-14 * env[0]):
            raise RuntimeError("adiabatic initial data not converged: raise Omega_start or N_ic")
    else:
        raise ValueError("trunc must be 'optimal' or 'all'")
    phi_s0 = np.sum(np.where(keep, G, 0.0), axis=0)
    dphi_s0 = np.sum(np.where(keep, H, 0.0), axis=0)
    ic0 = phi_s0.copy(); ic1 = dphi_s0 - phi_s0
    out = np.empty(n); steps = np.empty(n, dtype=np.int64)
    _batch3(s0, ic0, ic1, A1, A2, A3, a1, a2, a3, rtol, atol, _A, _B, _C, _E3, _E5, out, steps)
    return out, s0, steps

def uv_tail3(x1, x2, x3, a, kc, N=8):
    G, _ = adiabatic_GH3(x1, x2, x3, a[0], a[1], a[2], N)
    F = G[1:]
    out = np.zeros(x1.size)
    for i in range(x1.size):
        tot = 0.0; last = np.inf
        for n in range(1, N + 1):
            term = F[n - 1, i] * kc**(1 - 2 * n) / (2 * n - 1)
            if abs(term) > last:
                break
            tot += term; last = abs(term)
        out[i] = tot
    return out

def I_dirs(x1, x2, x3, p, du=0.5, kmin=1e-6, kc=100.0, Omega_start=150.0, N_ic=8, rtol=1e-12, chunk=400000):
    """I(n) for directions with n_i^2 = x_i (arrays)."""
    a = [2.0 * (1.0 - pi_) for pi_ in p]
    umin, umax = np.log(kmin), np.log(kc)
    U, WU = composite_gl(umin, umax, int(round((umax - umin) / du)), 8)
    kap = np.exp(U)
    nd = x1.size
    I = np.empty(nd); maxsteps = 0; bad = 0
    per = max(1, chunk // kap.size)
    for j0 in range(0, nd, per):
        sl = slice(j0, min(nd, j0 + per))
        K2 = (kap**2)[:, None]
        A1 = K2 * x1[None, sl]; A2 = K2 * x2[None, sl]; A3 = K2 * x3[None, sl]
        ph, s0, st = batch_phi3(A1, A2, A3, p, Omega_start, N_ic, rtol)
        maxsteps = max(maxsteps, int(st.max())); bad += int(np.sum(st < 0))
        D = ph.reshape(A1.shape) - 4 * pi / K2
        I[sl] = np.sum((WU * kap**3)[:, None] * D, axis=0)
    I += -4 * pi * kmin + uv_tail3(x1, x2, x3, a, kc)
    return I, maxsteps, bad

def angular_grid(nw_pan, ny_pan, ymax, nphi_pan):
    """nodes/weights: w (polar), phi (azimuth); returns arrays and the y-nodes of the pole part."""
    V, WV = composite_gl(0.0, 1.0, nw_pan, 8)
    w1 = 0.5 * V**4; ww1 = 0.5 * 4 * V**3 * WV
    Y, WY = composite_gl(0.0, ymax, ny_pan, 8)
    w2 = 1 - 0.5 * np.exp(-Y); ww2 = 0.5 * np.exp(-Y) * WY
    P, WP = composite_gl(0.0, 1.0, nphi_pan, 8)
    ph1 = (pi / 4) * P**4; wp1 = (pi / 4) * 4 * P**3 * WP
    ph = np.concatenate([ph1, (pi / 2 - ph1)[::-1]]); wp = np.concatenate([wp1, wp1[::-1]])
    return (np.concatenate([w1, w2]), np.concatenate([ww1, ww2]), Y, ph, wp)

def C3(p, pole=None, du=0.5, nw_pan=6, ny_pan=12, ymax=16.0, nphi_pan=2, kmin=1e-6, kc=100.0,
       nfit=16, verbose=True):
    """C for exponents p (sum p_i = 1).  pole = index of the polar axis (default: largest p)."""
    t0 = time.time()
    p = np.asarray(p, float)
    assert abs(p.sum() - 1) < 1e-12
    m = int(np.argmax(p)) if pole is None else int(pole)
    others = [i for i in range(3) if i != m]
    w, ww, Y, ph, wp = angular_grid(nw_pan, ny_pan, ymax, nphi_pan)
    W, PH = np.meshgrid(w, ph, indexing="ij")
    xm = W**2; xr = 1 - xm
    xa = xr * np.cos(PH)**2; xb = xr * np.sin(PH)**2
    xs = [None, None, None]
    xs[m] = xm.ravel(); xs[others[0]] = xa.ravel(); xs[others[1]] = xb.ravel()
    I, maxsteps, bad = I_dirs(xs[0], xs[1], xs[2], p, du=du, kmin=kmin, kc=kc)
    I = I.reshape(W.shape)
    Cmain = float(np.sum(ww[:, None] * wp[None, :] * I) / pi**3)
    # pole remainder per azimuth: I ~ K (1-w)^{-g} on the last nfit y-nodes
    ny = Y.size
    Ipole = I[-ny:, :]
    yy = Y[-nfit:]; delta = 0.5 * np.exp(-ymax)
    rem = 0.0; gs = []
    for j in range(ph.size):
        II = Ipole[-nfit:, j]
        if np.all(np.sign(II) == np.sign(II[0])) and np.all(II != 0):
            g, lnK = np.polyfit(yy, np.log(np.abs(II)), 1)
            Iend = np.sign(II[0]) * np.exp(lnK + g * ymax)
            rj = Iend * delta / (1 - g) if g < 1 else np.nan
        else:
            g, rj = np.nan, II[-1] * delta
        gs.append(g); rem += wp[j] * rj
    rem = float(rem / pi**3)
    out = dict(p=p.tolist(), pole=m, C=Cmain + rem, C_main=Cmain, remainder=rem,
               g_range=[float(np.nanmin(gs)), float(np.nanmax(gs))], max_steps=maxsteps, failed=bad,
               ndirs=int(W.size), seconds=time.time() - t0,
               params=dict(du=du, nw_pan=nw_pan, ny_pan=ny_pan, ymax=ymax, nphi_pan=nphi_pan, kmin=kmin, kc=kc))
    if verbose:
        print(f"p=({p[0]:+.6f},{p[1]:+.6f},{p[2]:+.6f}) pole={m} du={du} nw={nw_pan} ny={ny_pan} ymax={ymax} "
              f"nphi={nphi_pan}: C={out['C']:+.12f} [rem {rem:+.2e}, g {out['g_range'][0]:.3f}..{out['g_range'][1]:.3f}] "
              f"dirs {W.size} steps {maxsteps} fail {bad} {out['seconds']:.0f}s", flush=True)
    return out

def bkl(u):
    d = 1.0 + u + u * u
    return np.array([-u / d, (1.0 + u) / d, u * (1.0 + u) / d])
