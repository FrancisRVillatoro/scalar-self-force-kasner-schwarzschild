r"""
Switch-on test of the adiabatic definition of the Kasner coefficients C and G.

Kasner (p1, p2, p2), s = ln T, alpha1 = 2(1 - p1), alpha2 = 2(1 - p2).  The charge is switched on
near s = s_on with an infinitely differentiable step sigma(s), absent for s >= s_on + Delta/2 and
fully present for s <= s_on - Delta/2, whose derivative is the bump
    -d sigma/ds = (2/(Delta N)) B(u),  u = 2 (s - s_on)/Delta,
    B(u) = exp[beta (sqrt(1 - u^2) - 1) - 4 gamma/(1 - u^2)]  (|u| < 1),   N = int_{-1}^{1} B du.
With beta = 40, gamma = 0.05 the Fourier transform of B, normalized to one at zero frequency, is below
3e-15 for frequencies above 80 in the variable (u + 1)/2.

Scaled variables.  With s = s_on + t, k_z = a e^{-alpha1 s_on/2} and k_perp = b e^{-alpha2 s_on/2},
a mode with source 4 pi e^{lam s} sigma(s) is phi = e^{lam s_on} psi(t), where
    psi'' + w(t) psi = 4 pi e^{lam t} sigma(s_on + t),    w = a^2 e^{alpha1 t} + b^2 e^{alpha2 t},
does not depend on s_on.  The field point s = 0 is t = -s_on, so a single integration per mode gives
every s_on.  The adiabatic (retarded) modes obey the same equation with S = 1.

Per mode we integrate
  phase A: the adiabatic modes for lam = 1 and lam = alpha2, as chi = e^{-lam t} psi, from the
           point where sqrt(w) = Omega_start (adiabatic-series data) down to t = Delta/2;
  phase B: the differences switched minus adiabatic,
           u = delta psi^{(1)},            u'' + w u = -4 pi e^{t} m,
           v = a^2 delta psi^{(alpha1)},   v'' + w v = -4 pi a^2 e^{alpha1 t} m,
           m = 1 - sigma, integrated with the modes (m' = 2 B(2t/Delta)/(Delta N), m = 1 at Delta/2),
           from t = Delta/2, where u = -psi^{(1)} and, by the identity a^2 psi^{(alpha1)} +
           b^2 psi^{(alpha2)} = 4 pi of the adiabatic modes, v = -(4 pi - b^2 psi^{(alpha2)}),
           down to the last output time, recording u and v at t = -s_on for each s_on.
Then (q = 1, v0 = 1, beta = 1 - 2 p1)
    delta C(s_on) = e^{-s_on}/(2 pi^2) \int da \int b db  u(-s_on),
    delta G(s_on) = -e^{-2 s_on}/(2 pi^2 beta) \int da \int b db [v - a^2 e^{(1-alpha1) s_on} u](-s_on).
"""
import math
import numpy as np
import numba as nb
from scipy.integrate._ivp import dop853_coefficients as _d
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kasner_G"))
from drag_core import adiabatic_GH   # noqa: E402

_NS = _d.N_STAGES
_A = np.ascontiguousarray(_d.A[:_NS, :_NS])
_B = np.ascontiguousarray(_d.B)
_C = np.ascontiguousarray(_d.C[:_NS])
_E3 = np.ascontiguousarray(_d.E3)
_E5 = np.ascontiguousarray(_d.E5)
FOURPI = 4.0 * math.pi


@nb.njit(cache=True)
def bump(u, beta, gamma):
    """B(u) = exp[beta (sqrt(1-u^2) - 1) - 4 gamma/(1-u^2)] for |u| < 1, zero otherwise."""
    q = 1.0 - u * u
    if q <= 0.0:
        return 0.0
    return math.exp(beta * (math.sqrt(q) - 1.0) - 4.0 * gamma / q)


def bump_norm(beta, gamma, npan=400, nodes=20):
    """N = int_{-1}^{1} B(u) du by composite Gauss-Legendre."""
    from numpy.polynomial.legendre import leggauss
    x, w = leggauss(nodes)
    e = np.linspace(-1.0, 1.0, npan + 1)
    tot = 0.0
    for i in range(npan):
        uu = 0.5 * (e[i + 1] - e[i]) * x + 0.5 * (e[i + 1] + e[i])
        q = 1.0 - uu * uu
        tot += np.sum(0.5 * (e[i + 1] - e[i]) * w * np.exp(beta * (np.sqrt(q) - 1.0) - 4.0 * gamma / q))
    return tot


@nb.njit(cache=True)
def _rhs(t, y, f, phase, par):
    """par = (a2, b2, alpha1, alpha2, lam2, Delta, beta, gamma, Nnorm).
    phase 0: adiabatic chi_1, chi_2 (lam = 1, lam2); phase 1: differences u, v and m = 1 - sigma."""
    a2 = par[0]; b2 = par[1]; al1 = par[2]; al2 = par[3]; lam2 = par[4]; Delta = par[5]
    w = a2 * math.exp(al1 * t) + b2 * math.exp(al2 * t)
    f[0] = y[1]
    f[2] = y[3]
    if phase == 0:
        f[1] = -2.0 * y[1] - (1.0 + w) * y[0] + FOURPI
        f[3] = -2.0 * lam2 * y[3] - (lam2 * lam2 + w) * y[2] + FOURPI
        f[4] = 0.0
    else:
        half = 0.5 * Delta
        if t <= -half:
            m = 0.0
            f[4] = 0.0
        else:
            m = y[4]
            f[4] = 2.0 * bump(t / half, par[6], par[7]) / (Delta * par[8])
        f[1] = -w * y[0] - FOURPI * math.exp(t) * m
        f[3] = -w * y[2] - FOURPI * a2 * math.exp(al1 * t) * m


@nb.njit(cache=True)
def _dop853(t, tf, y, phase, par, tout, yout, rtol, atol, Am, Bv, Cv, E3, E5):
    """DOP853 from t down to tf (tf < t) for the 5-component system; if phase == 1 the solution is
    recorded at the decreasing times tout (all within [tf, t]). Returns nsteps (or -1)."""
    n = 5
    ns = 12
    K = np.zeros((ns + 1, n))
    yt = np.zeros(n); yn = np.zeros(n); f = np.zeros(n); fn = np.zeros(n)
    runmax = np.abs(y.copy())
    _rhs(t, y, f, phase, par)
    w0 = par[0] * math.exp(par[2] * t) + par[1] * math.exp(par[3] * t)
    h = min(0.01, 0.05 / math.sqrt(w0 + 1.0))
    nsteps = 0; nrej = 0
    jout = 0
    nout = tout.shape[0] if phase == 1 else 0
    while (t - tf) > 1e-14:
        target = tf
        if jout < nout:
            target = tout[jout]
        if h > (t - target):
            h = t - target
        hs = -h
        for i in range(n):
            K[0, i] = f[i]
        for st in range(1, ns):
            for i in range(n):
                acc = 0.0
                for j in range(st):
                    acc += Am[st, j] * K[j, i]
                yt[i] = y[i] + hs * acc
            _rhs(t + Cv[st] * hs, yt, fn, phase, par)
            for i in range(n):
                K[st, i] = fn[i]
        for i in range(n):
            acc = 0.0
            for j in range(ns):
                acc += Bv[j] * K[j, i]
            yn[i] = y[i] + hs * acc
        _rhs(t + hs, yn, fn, phase, par)
        for i in range(n):
            K[ns, i] = fn[i]
        # energy-norm scales: a derivative component is measured against sqrt(w) times its value
        # component, so that the cancellation in w y + source (both large for adiabatic modes) does
        # not force steps below the oscillation scale
        sw = math.sqrt(par[0] * math.exp(par[2] * t) + par[1] * math.exp(par[3] * t))
        e5n2 = 0.0; e3n2 = 0.0
        for i in range(n):
            sc = max(max(abs(y[i]), abs(yn[i])), runmax[i])
            if i == 1 or i == 3:
                sc = max(sc, sw * max(max(abs(y[i - 1]), abs(yn[i - 1])), runmax[i - 1]))
            sc = atol + rtol * sc
            e5 = 0.0; e3 = 0.0
            for j in range(ns + 1):
                e5 += E5[j] * K[j, i]
                e3 += E3[j] * K[j, i]
            e5 /= sc; e3 /= sc
            e5n2 += e5 * e5; e3n2 += e3 * e3
        if e5n2 == 0.0 and e3n2 == 0.0:
            err = 0.0
        else:
            err = h * e5n2 / math.sqrt((e5n2 + 0.01 * e3n2) * n)
        if err < 1.0:
            t = t + hs
            for i in range(n):
                y[i] = yn[i]; f[i] = fn[i]
                runmax[i] = max(runmax[i], abs(yn[i]))
            nsteps += 1
            if jout < nout and abs(t - tout[jout]) <= 1e-14:
                t = tout[jout]
                for i in range(n):
                    yout[jout, i] = y[i]
                jout += 1
            fac = 10.0 if err == 0.0 else min(10.0, 0.9 * err ** (-1.0 / 8.0))
            h = h * fac
        else:
            nrej += 1
            h = h * max(0.2, 0.9 * err ** (-1.0 / 8.0))
        if nsteps + nrej > 20000000:
            return -1
    return nsteps


@nb.njit(cache=True, parallel=True)
def _batch(a2, b2, t0, y0, al1, al2, Delta, beta, gamma, Nnorm, tout, rtol, atol, Am, Bv, Cv, E3, E5,
           out, steps):
    N = a2.shape[0]
    tsw = 0.5 * Delta
    lam2 = al2
    for i in nb.prange(N):
        par = np.array([a2[i], b2[i], al1, al2, lam2, Delta, beta, gamma, Nnorm])
        y = np.zeros(5)
        for k in range(4):
            y[k] = y0[i, k]
        nA = 0
        if t0[i] > tsw:
            dummy = np.zeros((1, 5))
            nA = _dop853(t0[i], tsw, y, 0, par, tout, dummy, rtol, atol, Am, Bv, Cv, E3, E5)
        # adiabatic data at t = tsw: psi = e^{lam t} chi, psi' = e^{lam t} (lam chi + chi')
        e1 = math.exp(tsw); e2 = math.exp(lam2 * tsw)
        p1 = e1 * y[0]; dp1 = e1 * (y[0] + y[1])
        p2 = e2 * y[2]; dp2 = e2 * (lam2 * y[2] + y[3])
        z = np.empty(5)
        z[0] = -p1; z[1] = -dp1
        z[2] = -(FOURPI - b2[i] * p2); z[3] = b2[i] * dp2
        z[4] = 1.0
        yo = np.zeros((tout.shape[0], 5))
        nB = _dop853(tsw, tout[tout.shape[0] - 1], z, 1, par, tout, yo, rtol, atol, Am, Bv, Cv, E3, E5)
        for j in range(tout.shape[0]):
            out[i, j, 0] = yo[j, 0]
            out[i, j, 1] = yo[j, 2]
            out[i, j, 2] = yo[j, 1]
            out[i, j, 3] = yo[j, 3]
        steps[i, 0] = nA
        steps[i, 1] = nB


def start_points(a2, b2, al1, al2, Omega_start, tmin):
    """t0 >= tmin with w(t0) = Omega_start^2 (tmin if w(tmin) already exceeds it); vectorized bisection."""
    O2 = Omega_start**2
    w = lambda t: a2 * np.exp(al1 * t) + b2 * np.exp(al2 * t)
    lo = np.full(a2.size, float(tmin)); hi = lo + 1.0
    done = w(lo) >= O2
    for _ in range(200):
        grow = (~done) & (w(hi) < O2)
        if not grow.any():
            break
        hi = np.where(grow, tmin + 2.0 * (hi - tmin), hi)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        below = w(mid) < O2
        lo = np.where(below, mid, lo); hi = np.where(below, hi, mid)
        if np.all(hi - lo < 1e-14 * np.maximum(1.0, np.abs(hi))):
            break
    return np.where(done, float(tmin), 0.5 * (lo + hi))


def run_nodes(a, b, p1, p2, Delta, son_list, beta=40.0, gamma=0.05, Omega_start=150.0, N_ic=8, rtol=1e-12,
              atol=1e-300):
    """u(-s_on), v(-s_on) for scaled wave numbers a, b (1-D arrays of equal length).
    Returns out[i, j, (u, v, u', v')], steps[i, (phase A, phase B)], t0."""
    a = np.asarray(a, float).ravel(); b = np.asarray(b, float).ravel()
    al1 = 2.0 * (1.0 - p1); al2 = 2.0 * (1.0 - p2)
    a2 = np.ascontiguousarray(a * a); b2 = np.ascontiguousarray(b * b)
    tsw = 0.5 * Delta
    t0 = start_points(a2, b2, al1, al2, Omega_start, tsw)
    Ap = a2 * np.exp(al1 * t0); Bp = b2 * np.exp(al2 * t0)
    y0 = np.zeros((a.size, 4))
    for k, lam in ((0, 1.0), (2, al2)):
        G, H = adiabatic_GH(Ap, Bp, al1, al2, lam, N_ic)
        g = np.sum(G, axis=0); hd = np.sum(H, axis=0)
        env = np.abs(G) + np.abs(H) / np.sqrt(Ap + Bp)
        if np.any(env[-1] > 1e-11 * np.max(env, axis=0)):
            raise RuntimeError("adiabatic initial data not converged: raise Omega_start or N_ic")
        y0[:, k] = g
        y0[:, k + 1] = hd - lam * g
    tout = np.ascontiguousarray(-np.asarray(son_list, float))
    if np.any(np.diff(tout) >= 0) or tout[0] >= -tsw:
        raise ValueError("s_on must increase and exceed Delta/2")
    out = np.zeros((a.size, tout.size, 4)); steps = np.zeros((a.size, 2), dtype=np.int64)
    Nn = bump_norm(beta, gamma)
    _batch(a2, b2, t0, y0, al1, al2, float(Delta), float(beta), float(gamma), Nn, tout, rtol, atol,
           _A, _B, _C, _E3, _E5, out, steps)
    if np.any(steps < 0):
        raise RuntimeError("step limit reached")
    return out, steps, t0
