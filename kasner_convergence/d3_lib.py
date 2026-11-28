r"""
Kasner modes and the coefficient C with the C kernels of d3_kernel.c (no Numba needed).

The functions reproduce fastmodes.batch_phi and compute_C.uv_tail of the Kasner code:
  phi_k(T=1) for A = k_z^2, B = k_perp^2 and exponents (p1, p2, p2), with the adiabatic start at
  Omega = Omega_start, initial data from the adiabatic series truncated at its smallest term
  (at most N_ic terms) and DOP853 at relative tolerance rtol down to s = 0.
"""
import os, ctypes, subprocess
from math import factorial, pi
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate._ivp import dop853_coefficients as _d

HERE = os.path.dirname(os.path.abspath(__file__))
_NS = _d.N_STAGES
_AM = np.ascontiguousarray(_d.A[:_NS, :_NS], dtype=np.float64).ravel()
_BV = np.ascontiguousarray(_d.B, dtype=np.float64)
_CV = np.ascontiguousarray(_d.C[:_NS], dtype=np.float64)
_E3 = np.ascontiguousarray(_d.E3, dtype=np.float64)
_E5 = np.ascontiguousarray(_d.E5, dtype=np.float64)
_LIB = None


# ----------------------------------------------------------------------------------------- C kernels
def build_lib(dest, src=os.path.join(HERE, "d3_kernel.c"), cc="gcc"):
    """compile the kernel into dest; returns the compiler version line."""
    cmd = [cc, "-O3", "-ffp-contract=off", "-fopenmp", "-fPIC", "-shared", "-o", dest, src, "-lm"]
    subprocess.check_call(cmd)
    return subprocess.run([cc, "--version"], capture_output=True, text=True).stdout.splitlines()[0]


def load_lib(path):
    global _LIB
    lib = ctypes.CDLL(path)
    i64 = ctypes.c_int64; dbl = ctypes.c_double
    f8 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    i8 = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
    lib.d3_start_points.argtypes = [i64, f8, f8, dbl, dbl, dbl, f8]
    lib.d3_start_points.restype = None
    lib.d3_batch.argtypes = [i64, f8, f8, f8, f8, f8, dbl, dbl, dbl, dbl, f8, f8, f8, f8, f8, f8, i8]
    lib.d3_batch.restype = None
    _LIB = lib
    return lib


# ------------------------------------------------------------------------------- adiabatic series
def _series_mul(x, y):
    """Product of truncated power series; x, y have shape (K+1, ...)."""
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


def adiabatic_GH(A, B, a, b, N):
    """G[n], H[n] (n = 0..N): value and s-derivative at s = 0 of the n-th term of the adiabatic series
    for the source 4 pi e^s and Omega^2 = A e^{a s} + B e^{b s} (A, B arrays)."""
    A = np.asarray(A, dtype=float); B = np.asarray(B, dtype=float)
    A, B = np.broadcast_arrays(A, B)
    K = 2 * N + 1
    shape = (K + 1,) + A.shape
    W = np.zeros(shape); E = np.zeros(shape)
    for k in range(K + 1):
        W[k] = A * a**k / factorial(k) + B * b**k / factorial(k)
        E[k] = 1.0 / factorial(k)
    R = _series_inv(W)
    phi = 4 * pi * _series_mul(E, R)
    G = np.zeros((N + 1,) + A.shape); H = np.zeros((N + 1,) + A.shape)
    for n in range(N + 1):
        G[n] = phi[0]; H[n] = phi[1]
        if n < N:
            phi = -_series_mul(_series_d2(phi), R)
    return G, H


# ------------------------------------------------------------------------------------- the modes
def batch_phi(A, B, p1, p2, Omega_start=150.0, N_ic=8, rtol=1e-12, atol=1e-300, trunc="all"):
    """phi_k(T=1) for arrays A = k_z^2, B = k_perp^2 (q = 1); returns phi, s0, accepted steps.
    trunc = "all": the initial data are the sum of the N_ic + 1 terms of the adiabatic series, which at
    Omega >= Omega_start converges far beyond N_ic (checked); trunc = "optimal": the series is cut where
    |G[n]| first grows, the rule of fastmodes.batch_phi, which stops early where a term crosses zero."""
    A = np.ascontiguousarray(np.asarray(A, dtype=float).ravel())
    B = np.ascontiguousarray(np.asarray(B, dtype=float).ravel())
    a = 2.0 * (1.0 - p1); b = 2.0 * (1.0 - p2)
    n = A.size
    s0 = np.empty(n)
    _LIB.d3_start_points(n, A, B, a, b, Omega_start, s0)
    Ap = A * np.exp(a * s0); Bp = B * np.exp(b * s0)
    G, H = adiabatic_GH(Ap, Bp, a, b, N_ic)
    if trunc == "optimal":
        absG = np.abs(G)
        keep = np.ones_like(G, dtype=bool)
        for k in range(1, N_ic + 1):
            keep[k] = keep[k - 1] & (absG[k] <= absG[k - 1])
    else:
        keep = np.ones_like(G, dtype=bool)
        env = np.abs(G) + np.abs(H) / np.sqrt(Ap + Bp)
        if np.any(env[-1] > 1e-14 * env[0]):
            raise RuntimeError("adiabatic initial data not converged: raise Omega_start or N_ic")
    phi_s0 = np.sum(np.where(keep, G, 0.0), axis=0)
    dphi_s0 = np.sum(np.where(keep, H, 0.0), axis=0)
    ic0 = np.ascontiguousarray(phi_s0)
    ic1 = np.ascontiguousarray(dphi_s0 - phi_s0)
    out = np.empty(n); steps = np.empty(n, dtype=np.int64)
    _LIB.d3_batch(n, s0, ic0, ic1, A, B, a, b, rtol, atol, _AM, _BV, _CV, _E3, _E5, out, steps)
    if np.any(steps < 0):
        raise RuntimeError("step limit reached")
    return out, s0, steps


def uv_tail(c, a, b, kc, N=8):
    """int_{kc}^infty k^2 (phi - 4 pi/k^2) dk from the adiabatic series, optimally truncated."""
    G, H = adiabatic_GH(c * c, 1 - c * c, a, b, N)
    F = G[1:]
    out = np.zeros_like(c)
    for i in range(c.size):
        tot = 0.0; last = np.inf
        for n in range(1, N + 1):
            term = F[n - 1, i] * kc**(1 - 2 * n) / (2 * n - 1)
            if abs(term) > last:
                break
            tot += term; last = abs(term)
        out[i] = tot
    return out


def gl_panels(edges, nodes=8):
    """Gauss-Legendre nodes and weights on consecutive panels with the given edges; panel index of each node."""
    x, w = leggauss(nodes)
    X = []; W = []; P = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        X.append(0.5 * (hi - lo) * x + 0.5 * (hi + lo))
        W.append(0.5 * (hi - lo) * w)
        P.append(np.full(nodes, i))
    return np.concatenate(X), np.concatenate(W), np.concatenate(P)
