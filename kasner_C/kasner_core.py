r"""
Core routines for the regular self-field of a comoving scalar charge in a
Kasner spacetime.

Metric (future singularity at T -> 0, time runs towards decreasing T):
    ds^2 = -dT^2 + T^{2 p1} dz^2 + T^{2 p2} (dx^2 + dy^2),   p1 + 2 p2 = 1.

For a charge q = 1 at the spatial origin, the Fourier mode phi_k(T) of the
retarded field satisfies, with s = ln T,
    phi_ss + Omega^2(s) phi = 4 pi e^s,
    Omega^2 = A e^{a s} + B e^{b s},  A = k_z^2,  B = k_perp^2,
    a = 2(1 - p1),  b = 2(1 - p2).
The retarded solution (charge present for all past times, s -> +infinity)
is the solution with no free oscillations as s -> +infinity, i.e. the
adiabatic particular solution there.  At T = 1 the leading singular field
q/epsilon has Fourier transform 4 pi / (k_z^2 + k_perp^2), and
    Phi^R(T=1) = (2 pi)^{-3} \int d^3k [phi_k(0) - 4 pi / k^2] = C,
with Phi^R(T) = C q / T by the Kasner homothety.
"""
import numpy as np
from math import factorial, pi
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# ---------------------------------------------------------------------------
# Adiabatic series via truncated Taylor series in s (vectorised over A, B)
# ---------------------------------------------------------------------------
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
    """
    Returns G[n], H[n] (n = 0..N): value and s-derivative at s = 0 of the
    n-th term of the adiabatic series for unit source 4 pi e^s and
    Omega^2 = A e^{a s} + B e^{b s}.  A, B may be arrays (broadcast).
    """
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

# ---------------------------------------------------------------------------
# Retarded mode at s = 0 by integrating from an adiabatic start s0
# ---------------------------------------------------------------------------
class KasnerModes:
    def __init__(self, p1, p2, Omega_start=40.0, N_ic=6, rtol=1e-12,
                 method="DOP853"):
        self.p1, self.p2 = p1, p2
        self.a = 2 * (1 - p1); self.b = 2 * (1 - p2)
        self.Omega_start = Omega_start
        self.N_ic = N_ic
        self.rtol = rtol
        self.method = method

    def Omega2(self, s, A, B):
        return A * np.exp(self.a * s) + B * np.exp(self.b * s)

    def start_point(self, A, B):
        """s0 >= 0 with Omega^2(s0) = Omega_start^2 (0 if already adiabatic)."""
        O2 = self.Omega_start**2
        if A + B >= O2:
            return 0.0
        f = lambda s: self.Omega2(s, A, B) - O2
        hi = 1.0
        while f(hi) < 0:
            hi *= 2.0
            if hi > 1e4:
                raise RuntimeError("cannot reach adiabatic regime")
        return brentq(f, 0.0, hi, xtol=1e-14, rtol=1e-14)

    def series_ic(self, s0, A, B):
        """Adiabatic data (phi, phi_s) at s0, optimally truncated."""
        Ap = A * np.exp(self.a * s0); Bp = B * np.exp(self.b * s0)
        G, H = adiabatic_GH(Ap, Bp, self.a, self.b, self.N_ic)
        # optimal truncation (stop when terms start growing)
        phi = 0.0; dphi = 0.0; last = np.inf; nused = 0; err = 0.0
        for n in range(self.N_ic + 1):
            if abs(G[n]) > last:
                break
            phi += G[n]; dphi += H[n]; last = abs(G[n]); nused = n
            err = abs(G[n])
        scale = np.exp(s0)
        return phi * scale, dphi * scale, nused, err * scale

    def phi0(self, A, B, return_info=False):
        """Retarded mode value phi_k at s = 0 (T = 1)."""
        s0 = self.start_point(A, B)
        if s0 == 0.0:
            G, H = adiabatic_GH(A, B, self.a, self.b, self.N_ic)
            val = 0.0; last = np.inf
            for n in range(self.N_ic + 1):
                if abs(G[n]) > last:
                    break
                val += G[n]; last = abs(G[n])
            return (val, dict(s0=0.0, nfev=0)) if return_info else val
        ph, dph, nused, err = self.series_ic(s0, A, B)
        # scaled variable chi = phi e^{-s}: chi_ss = -2 chi_s -(1+Omega^2) chi + 4 pi
        a, b = self.a, self.b
        def rhs(s, y):
            O2 = A * np.exp(a * s) + B * np.exp(b * s)
            return [y[1], -2.0 * y[1] - (1.0 + O2) * y[0] + 4 * pi]
        es = np.exp(-s0)
        chi0 = ph * es; dchi0 = dph * es - chi0
        sol = solve_ivp(rhs, (s0, 0.0), [chi0, dchi0], method=self.method,
                        rtol=self.rtol, atol=1e-30)
        val = sol.y[0, -1]
        if return_info:
            return val, dict(s0=s0, nfev=sol.nfev, nused=nused, icerr=err,
                             status=sol.status)
        return val

    def dphi(self, kappa, c):
        """Delta phi = phi_k(T=1) - 4 pi / kappa^2 for k_z = kappa c, k_perp = kappa sqrt(1-c^2)."""
        A = (kappa * c)**2; B = kappa**2 * (1 - c * c)
        return self.phi0(A, B) - 4 * pi / kappa**2

    def high_k_coeffs(self, c, N):
        """F_n(c), n = 1..N such that Delta phi ~ sum_n F_n kappa^{-2n-2} (kappa -> inf)."""
        G, H = adiabatic_GH(c * c, 1 - c * c, self.a, self.b, N)
        return G[1:]

    def high_k_tail(self, c, kappa_c, N):
        r"""\int_{kappa_c}^\infty kappa^2 Delta phi d kappa from the adiabatic series (optimally truncated)."""
        F = self.high_k_coeffs(c, N)
        tot = 0.0; last = np.inf
        for n in range(1, N + 1):
            term = F[n - 1] * kappa_c**(1 - 2 * n) / (2 * n - 1)
            if abs(term) > last:
                break
            tot += term; last = abs(term)
        return tot
