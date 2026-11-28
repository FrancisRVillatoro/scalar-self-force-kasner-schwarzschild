r"""
Retarded Fourier modes in Kasner for an exponential source, and the first-order (in the residual
velocity) self-force on a scalar charge moving along the stretched direction.

Metric (future singularity at T -> 0; time runs towards decreasing T):
    ds^2 = -dT^2 + T^{2 p1} dz^2 + T^{2 p2} (dx^2 + dy^2),   p1 + 2 p2 = 1.
With s = ln T and k_z = kappa c, k_perp = kappa sqrt(1-c^2), a mode with source 4 pi e^{lam s} obeys
    phi_ss + u(s) phi = 4 pi e^{lam s},   u = Omega^2 = A e^{a s} + B e^{b s},
    A = k_z^2,  B = k_perp^2,  a = 2(1 - p1),  b = 2(1 - p2).
The retarded solution is the one that follows the source adiabatically as s -> +infinity
(source present for all past times).  lam = 1 is the comoving charge (coefficient C).

Moving charge.  A geodesic with conserved momentum p_z has physical velocity v = p_z T^{-p1}
relative to the comoving observers; with v = v0 at T = 1 its coordinate position, measured
from its position at T = 1, is z_p(s) = Z (e^{beta s} - 1), beta = 1 - 2 p1, Z = -v0/beta.
To first order in v0 the source is rho = (q/sqrt(-g)) [delta^3(x) - z_p(T) d_z delta^3(x)], so the
first-order mode is -i k_z psi_k with
    psi_ss + u psi = 4 pi e^s z_p(s) = 4 pi Z (e^{a s} - e^{s})      (1 + beta = a),
i.e. psi = Z (phi^{(a)} - phi^{(1)}), and the comoving gradient at the particle is
    d_z Phi(T=1) = (2 pi)^{-3} \int d^3k  k_z^2 psi_k(0).
Large-kappa (adiabatic) expansion: psi = sum_n psi_n with psi_n(0) homogeneous of degree -2n-2.
psi_0(0) = 0 (z_p(0) = 0); k_z^2 psi_1 is the only non-integrable term (degree -2), and it is the
Fourier transform of the degree -1 part of the singular field gradient in comoving coordinates.
The singular field has no degree-0 part in its gradient at first order in v (Appendix B of the article), so
    G = d_z Phi^R(T=1) / v0 = (1/(2 pi^2 v0)) \int_0^1 dc \int_0^infty kappa^2 dkappa
                               kappa^2 c^2 [psi(0) - psi_1(0)].
To avoid cancellation, psi - psi_0 - psi_1 = Z (R^{(a)} - R^{(1)}) is integrated directly:
    R = phi - phi_0 - phi_1,   R'' + u R = -(phi_1)'',   chi = R e^{-lam s}:
    chi'' + 2 lam chi' + (lam^2 + u) chi = -h(s),   h = e^{-lam s} (phi_1)'' (closed form below).
"""
import numpy as np
import numba as nb
from math import factorial, pi
from scipy.integrate._ivp import dop853_coefficients as _d

# ---------------------------------------------------------------------------------------------
# adiabatic series by truncated Taylor series in s (vectorised), source 4 pi e^{lam s}
# ---------------------------------------------------------------------------------------------
def _series_mul(x, y):
    K = x.shape[0] - 1
    out = np.zeros_like(x)
    for k in range(K + 1):
        acc = 0.0
        for j in range(k + 1):
            acc = acc + x[j] * y[k - j]
        out[k] = acc
    return out


def _series_inv(w):
    K = w.shape[0] - 1
    r = np.zeros_like(w)
    r[0] = 1.0 / w[0]
    for k in range(1, K + 1):
        acc = 0.0
        for j in range(1, k + 1):
            acc = acc + w[j] * r[k - j]
        r[k] = -acc * r[0]
    return r


def _series_d2(x):
    K = x.shape[0] - 1
    out = np.zeros_like(x)
    for k in range(K - 1):
        out[k] = (k + 2) * (k + 1) * x[k + 2]
    return out


def adiabatic_GH(A, B, a, b, lam, N):
    """G[n], H[n] (n = 0..N): value and s-derivative at s = 0 of the n-th adiabatic term for the
    source 4 pi e^{lam s} and u = A e^{a s} + B e^{b s} (A, B broadcastable arrays)."""
    A = np.asarray(A, dtype=float); B = np.asarray(B, dtype=float)
    A, B = np.broadcast_arrays(A, B)
    K = 2 * N + 1
    shape = (K + 1,) + A.shape
    W = np.zeros(shape); E = np.zeros(shape)
    for k in range(K + 1):
        W[k] = A * a**k / factorial(k) + B * b**k / factorial(k)
        E[k] = lam**k / factorial(k)
    R = _series_inv(W)
    phi = 4 * pi * _series_mul(E, R)
    G = np.zeros((N + 1,) + A.shape); H = np.zeros((N + 1,) + A.shape)
    for n in range(N + 1):
        G[n] = phi[0]; H[n] = phi[1]
        if n < N:
            phi = -_series_mul(_series_d2(phi), R)
    return G, H


def truncated_sum(G, H, nmin):
    """Optimally truncated sums of G[n], H[n] for n >= nmin (stop where |G[n]| starts growing,
    the rule being applied to the whole series from n = 0)."""
    absG = np.abs(G)
    keep = np.ones_like(G, dtype=bool)
    for k in range(1, G.shape[0]):
        keep[k] = keep[k - 1] & (absG[k] <= absG[k - 1])
    keep[:nmin] = False
    return np.sum(np.where(keep, G, 0.0), axis=0), np.sum(np.where(keep, H, 0.0), axis=0)


# ---------------------------------------------------------------------------------------------
# DOP853 (coefficients from SciPy), numba
# ---------------------------------------------------------------------------------------------
_NS = _d.N_STAGES
_A = np.ascontiguousarray(_d.A[:_NS, :_NS])
_B = np.ascontiguousarray(_d.B)
_C = np.ascontiguousarray(_d.C[:_NS])
_E3 = np.ascontiguousarray(_d.E3)
_E5 = np.ascontiguousarray(_d.E5)


def h_coeffs(a, b, lam):
    """Coefficients of N(Ea, Eb) = h u^6 = c40 Ea^4 + c31 Ea^3 Eb + c22 Ea^2 Eb^2 + c13 Ea Eb^3 + c04 Eb^4,
    with Ea = A e^{a s}, Eb = B e^{b s}, h = e^{-lam s} (phi_1)'' / (4 pi) (derived with sympy, derive_source.py).
    Written this way the source has no cancellation where one exponential dominates: c04 = 0 for lam = b
    and c40 = 0 for lam = a exactly."""
    L = lam
    c04 = -(b - L)**2 * (2*b - L)**2
    c13 = (a**4 - 10*a**3*b + 4*a**3*L + 38*a**2*b**2 - 32*a**2*b*L + 7*a**2*L**2 - 66*a*b**3
           + 88*a*b**2*L - 40*a*b*L**2 + 6*a*L**3 + 21*b**4 - 12*b**3*L - 19*b**2*L**2 + 18*b*L**3 - 4*L**4)
    c22 = (-14*a**4 + 84*a**3*b - 20*a**3*L - 164*a**2*b**2 + 56*a**2*b*L + a**2*L**2 + 84*a*b**3
           + 56*a*b**2*L - 80*a*b*L**2 + 18*a*L**3 - 14*b**4 - 20*b**3*L + b**2*L**2 + 18*b*L**3 - 6*L**4)
    c31 = (21*a**4 - 66*a**3*b - 12*a**3*L + 38*a**2*b**2 + 88*a**2*b*L - 19*a**2*L**2 - 10*a*b**3
           - 32*a*b**2*L - 40*a*b*L**2 + 18*a*L**3 + b**4 + 4*b**3*L + 7*b**2*L**2 + 6*b*L**3 - 4*L**4)
    c40 = -(a - L)**2 * (2*a - L)**2
    return np.array([c40, c31, c22, c13, c04])


@nb.njit(cache=True)
def _src(s, A, B, a, b, lam, rem, hc):
    """source of the chi equation and u = Omega^2 at s."""
    ea = A * np.exp(a * s); eb = B * np.exp(b * s)
    u0 = ea + eb
    if rem == 0:
        return 4.0 * np.pi, u0
    i1 = 1.0 / u0
    N = (hc[0] * ea**4 + hc[1] * ea**3 * eb + hc[2] * ea**2 * eb**2 + hc[3] * ea * eb**3
         + hc[4] * eb**4)
    h = N * i1**6
    return -4.0 * np.pi * h, u0


@nb.njit(cache=True)
def _rhs(s, y0, y1, A, B, a, b, lam, rem, hc):
    src, u0 = _src(s, A, B, a, b, lam, rem, hc)
    return y1, -2.0 * lam * y1 - (lam * lam + u0) * y0 + src


@nb.njit(cache=True)
def _integrate(s0, y0, y1, A, B, a, b, lam, rem, hc, rtol, atol, Am, Bv, Cv, E3, E5):
    """DOP853 from s0 down to 0. Returns chi(0), chi_s(0), nsteps, nrejected."""
    ns = 12
    K0 = np.zeros(ns + 1); K1 = np.zeros(ns + 1)
    t = s0
    tf = 0.0
    direction = -1.0
    f0, f1 = _rhs(t, y0, y1, A, B, a, b, lam, rem, hc)
    O = np.sqrt(A * np.exp(a * t) + B * np.exp(b * t) + 1.0 + lam * lam)
    h = min(0.01, 0.05 / O)
    nsteps = 0; nrej = 0
    smax0 = abs(y0); smax1 = abs(y1)      # running maxima of the error scales (never decrease)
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
            k0, k1 = _rhs(t + Cv[st] * hs, y0 + hs * dy0, y1 + hs * dy1, A, B, a, b, lam, rem, hc)
            K0[st] = k0; K1[st] = k1
        n0 = 0.0; n1 = 0.0
        for j in range(ns):
            n0 += Bv[j] * K0[j]
            n1 += Bv[j] * K1[j]
        yn0 = y0 + hs * n0; yn1 = y1 + hs * n1
        fn0, fn1 = _rhs(t + hs, yn0, yn1, A, B, a, b, lam, rem, hc)
        K0[ns] = fn0; K1[ns] = fn1
        # error scale: the largest of the current solution, the local particular-solution scale
        # |src|/(lam^2+u) and their running maxima since s0 (a pure relative test stalls when chi
        # or the source pass close to zero; the solution grows towards s = 0 in all cases used)
        srcm, um = _src(t + hs, A, B, a, b, lam, rem, hc)
        est0 = abs(srcm) / (lam * lam + um)
        est1 = est0 * np.sqrt(lam * lam + um)
        sc0 = atol + rtol * max(max(abs(y0), abs(yn0)), max(est0, smax0))
        sc1 = atol + rtol * max(max(abs(y1), abs(yn1)), max(est1, smax1))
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
            smax0 = max(smax0, max(abs(yn0), est0)); smax1 = max(smax1, max(abs(yn1), est1))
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
def _start_point(A, B, a, b, Omega_start):
    O2 = Omega_start * Omega_start
    if A + B >= O2:
        return 0.0
    lo = 0.0; hi = 1.0
    while A * np.exp(a * hi) + B * np.exp(b * hi) < O2:
        hi *= 2.0
        if hi > 1e4:
            return -1.0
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
def _batch(s0, ic0, ic1, A, B, a, b, lam, rem, hc, rtol, atol, Am, Bv, Cv, E3, E5, out, steps):
    for i in nb.prange(s0.shape[0]):
        if s0[i] == 0.0:
            out[i] = ic0[i]
            steps[i] = 0
        else:
            y0, y1, nst, nrj = _integrate(s0[i], ic0[i], ic1[i], A[i], B[i], a, b, lam, rem, hc,
                                          rtol, atol, Am, Bv, Cv, E3, E5)
            out[i] = y0
            steps[i] = nst


def batch_mode(A, B, p1, p2, lam, rem, Omega_start=150.0, N_ic=8, rtol=1e-12, atol=1e-300):
    """At T = 1 (s = 0), for arrays A = k_z^2, B = k_perp^2:
       rem = 0: phi^{(lam)}(0), the retarded mode for the source 4 pi e^{lam s};
       rem = 1: R^{(lam)}(0) = phi - phi_0 - phi_1 at s = 0 (adiabatic remainder)."""
    A = np.ascontiguousarray(np.asarray(A, dtype=float).ravel())
    B = np.ascontiguousarray(np.asarray(B, dtype=float).ravel())
    a = 2.0 * (1.0 - p1); b = 2.0 * (1.0 - p2)
    n = A.size
    s0 = np.empty(n)
    for i in range(n):
        s0[i] = _start_point(A[i], B[i], a, b, Omega_start)
    if np.any(s0 < 0):
        raise RuntimeError("adiabatic start not reached for some modes")
    Ap = A * np.exp(a * s0); Bp = B * np.exp(b * s0)
    G, H = adiabatic_GH(Ap, Bp, a, b, lam, N_ic)
    # at Omega >= Omega_start the series converges geometrically far beyond N_ic: sum all terms
    # (an optimal-truncation test can stop early at an accidental zero of a term, which matters
    # for the remainder R, whose leading term is n = 2)
    nmin = 2 if rem else 0
    g = np.sum(G[nmin:], axis=0); hd = np.sum(H[nmin:], axis=0)
    env = np.abs(G) + np.abs(H) / np.sqrt(Ap + Bp)
    if np.any(env[-1] > 1e-9 * np.max(env[nmin:], axis=0)):
        raise RuntimeError("adiabatic initial data not converged: raise Omega_start or N_ic")
    # chi = e^{-lam s} (phi or R); the series at s0 is for the source scaled by e^{lam s0}
    ic0 = g.copy()
    ic1 = hd - lam * g
    out = np.empty(n); steps = np.empty(n, dtype=np.int64)
    _batch(s0, ic0, ic1, A, B, a, b, float(lam), int(rem), h_coeffs(a, b, float(lam)), rtol, atol,
           _A, _B, _C, _E3, _E5, out, steps)
    if np.any(steps < 0):
        raise RuntimeError(f"step limit reached in {int(np.sum(steps < 0))} modes")
    return out, s0, steps


def drag_coefficients(c, p1, p2, N):
    """Psi_n(c), n = 0..N: psi_n(s=0) = Psi_n(c) kappa^{-2n-2} for v0 = 1 (Z = -1/beta)."""
    a = 2.0 * (1.0 - p1); b = 2.0 * (1.0 - p2); beta = 1.0 - 2.0 * p1
    Z = -1.0 / beta
    Ga, _ = adiabatic_GH(c * c, 1 - c * c, a, b, a, N)
    G1, _ = adiabatic_GH(c * c, 1 - c * c, a, b, 1.0, N)
    return Z * (Ga - G1)


def I1_closed(kappa, c, p1, p2):
    """kappa^2 c^2 psi_1(0) for v0 = 1, closed form: 4 pi c^2 [4 p2 - 2 p1 - 1 - 4 (p2 - p1) c^2] / kappa^2."""
    return 4 * pi * c**2 * (4 * p2 - 2 * p1 - 1 - 4 * (p2 - p1) * c**2) / kappa**2
