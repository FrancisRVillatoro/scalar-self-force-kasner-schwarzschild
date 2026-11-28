r"""
Scalar charge in radial free fall (E = 1, M = 1) into a Schwarzschild black
hole, followed through the horizon towards r = 0.  The charge is created at
r = r0 (zero field on the two null lines through the creation event).

Kruskal coordinates (dimensionful): U = -4 e^{-u/4}, V = 4 e^{v/4},
    ds^2 = -F dU dV + r^2 dOmega^2,  F = (2/r) e^{-r/2},
    16 - U V = h(r) := 16 [1 - (1 - r/2) e^{r/2}].
Mode decomposition with the charge on the axis:  Phi(theta = 0) = sum_l psi_l / r,
    psi_l,UV + Vl psi_l = (2l+1)(q/2) \int d tau  delta(U-Up) delta(V-Vp) / r_p,
    Vl = e^{-r/2}/(2 r) [ l(l+1)/r^2 + 2/r^3 ].
The singular field gives psi_l -> q for every l at the particle, so
    Phi^R = (1/r) sum_l (psi_l - q)   (+ zero-sum O(l^-2) remainders).

Grid: offsets from the end corner, a = U_end - U, b = V_end - V, geometric
(a_i = D_U exp(-L_U i/N)), so that cells shrink like (distance to corner).
Second-order diamond scheme with the potential averaged over the four corners.
"""
import numpy as np
import numba as nb
from math import sqrt, log, exp

SQ2 = sqrt(2.0)

# ------------------------------------------------------------------ worldline
def _w_of_r(r):
    """v - v_end along the E=1 infaller: 4[ln(1+y) - y + y^2/2 - y^3/3], y = sqrt(r/2)."""
    r = np.asarray(r, dtype=float)
    y = np.sqrt(r / 2)
    out = np.empty_like(y)
    small = y < 0.2
    ys = y[small]
    acc = np.zeros_like(ys)
    for k in range(4, 40):
        acc += 4.0 * (-1)**(k + 1) * ys**k / k
    out[small] = acc
    yl = y[~small]
    out[~small] = 4.0 * (np.log1p(yl) - yl + yl**2 / 2 - yl**3 / 3)
    return out

def h_of_r(r):
    """h(r) = 16[1 - (1 - r/2) e^{r/2}] = 16 sum_{n>=2} (n-1) x^n / n!, x = r/2."""
    r = np.asarray(r, dtype=float)
    x = r / 2
    out = np.empty_like(x)
    small = x < 0.3
    xs = x[small]
    acc = np.zeros_like(xs); fact = 1.0
    for n in range(2, 40):
        fact = 1.0
        for m in range(2, n + 1):
            fact *= m
        acc += (n - 1) * xs**n / fact
    out[small] = 16 * acc
    xl = x[~small]
    out[~small] = 16 * (-np.expm1(xl) + xl * np.exp(xl))
    return out

@nb.njit(cache=True)
def r_of_d(d, rguess):
    """Solve h(r) = d by Newton (h' = 4 r e^{r/2})."""
    r = rguess
    if r <= 0.0:
        r = sqrt(max(d, 1e-300) / 2.0)
    for it in range(100):
        x = 0.5 * r
        if x < 0.3:
            acc = 0.0; xn = x * x; fact = 2.0
            for n in range(2, 30):
                acc += (n - 1) * xn / fact
                xn *= x; fact *= (n + 1)
            hh = 16.0 * acc
        else:
            hh = 16.0 * (-(exp(x) - 1.0) + x * exp(x))
        dh = 4.0 * r * exp(x)
        dr = (hh - d) / dh
        rn = r - dr
        if rn <= 0.0:
            rn = 0.5 * r
        if abs(rn - r) < 1e-15 * r:
            r = rn
            break
        r = rn
    return r

class Infaller:
    def __init__(self, r0):
        self.r0 = r0
        self.tau_end = SQ2 / 3 * r0**1.5
        self.V_end = 4.0 * exp(self.tau_end / 4.0)
        self.U_end = 16.0 / self.V_end
    def tau_s(self, r):
        return SQ2 / 3 * np.asarray(r)**1.5
    def b(self, r):
        return -self.V_end * np.expm1(_w_of_r(r) / 4.0)
    def a(self, r):
        r = np.asarray(r, dtype=float)
        b = self.b(r)
        V = self.V_end - b
        return (-16.0 * b + h_of_r(r) * self.V_end) / (V * self.V_end)
    def solve_r(self, target, which, rmin):
        """r on the worldline with a(r) = target (which='a') or b(r) = target."""
        f = self.a if which == "a" else self.b
        target = np.asarray(target, dtype=float)
        lo = np.full(target.shape, np.log(rmin * 0.999999))
        hi = np.full(target.shape, np.log(self.r0 * 1.000001))
        for it in range(200):
            mid = 0.5 * (lo + hi)
            val = f(np.exp(mid))
            up = val > target
            hi = np.where(up, mid, hi)
            lo = np.where(up, lo, mid)
        return np.exp(0.5 * (lo + hi))

def smooth_step(x):
    """C-infinity step: 0 for x<=0, 1 for x>=1."""
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    out[x >= 1] = 1.0
    m = (x > 0) & (x < 1)
    xm = x[m]
    f = np.exp(-1.0 / xm); g = np.exp(-1.0 / (1.0 - xm))
    out[m] = f / (f + g)
    return out

# ------------------------------------------------------------------ grid
def build_grid(wl, rmin, N):
    D_U = float(wl.a(np.array([wl.r0]))[0]); D_V = float(wl.b(np.array([wl.r0]))[0])
    d_U = float(wl.a(np.array([rmin]))[0]); d_V = float(wl.b(np.array([rmin]))[0])
    LU = log(D_U / d_U); LV = log(D_V / d_V)
    xi = np.arange(N + 1) / N
    a = D_U * np.exp(-LU * xi); b = D_V * np.exp(-LV * xi)
    a[0] = D_U; b[0] = D_V
    return a, b

@nb.njit(cache=True, parallel=True)
def cell_coeffs(a, b, U_end, V_end):
    N = a.size - 1
    g0 = np.empty((N, N)); g1 = np.empty((N, N))
    for i in nb.prange(N):
        rg = 0.0
        ac = 0.5 * (a[i] + a[i + 1]); da = a[i] - a[i + 1]
        for j in range(N):
            bc = 0.5 * (b[j] + b[j + 1]); db = b[j] - b[j + 1]
            d = ac * V_end + bc * U_end - ac * bc
            r = r_of_d(d, rg)
            rg = r
            area = da * db
            er = exp(-0.5 * r)
            g1[i, j] = 0.25 * area * er / (2.0 * r**3)   # multiplies l(l+1)
            g0[i, j] = 0.25 * area * er / r**4
    return g0, g1

def worldline_cells(wl, a, b, rmin, switch=0.0):
    r"""Segments of the worldline inside cells: arrays (i, j, Zc) with
    Zc = \int dtau / r = sqrt(2)(sqrt(r_in) - sqrt(r_out))."""
    rA = wl.solve_r(a[1:-1], "a", rmin)
    rB = wl.solve_r(b[1:-1], "b", rmin)
    rs = np.sort(np.concatenate([[wl.r0, rmin], rA, rB]))[::-1]
    rs = rs[np.concatenate([[True], np.diff(rs) < 0])]
    ra, rb = rs[:-1], rs[1:]
    rm = np.sqrt(ra * rb)
    am = wl.a(rm); bm = wl.b(rm)
    # a, b descending: cell i with a[i] >= am > a[i+1]
    i = np.searchsorted(-a, -am, side="right") - 1
    j = np.searchsorted(-b, -bm, side="right") - 1
    Z = SQ2 * (np.sqrt(ra) - np.sqrt(rb))
    if switch > 0.0:
        # smooth switch-on q(tau) = S(tau/switch), S C-infinity step: integrate q/r dtau numerically
        xg, wg = np.polynomial.legendre.leggauss(24)
        ta = wl.tau_end - wl.tau_s(ra); tb = wl.tau_end - wl.tau_s(rb)
        sel = ta < switch
        for k in np.where(sel)[0]:
            t = 0.5 * (tb[k] - ta[k]) * xg + 0.5 * (tb[k] + ta[k])
            rr = (3.0 / SQ2 * (wl.tau_end - t))**(2.0 / 3.0)
            Z[k] = 0.5 * (tb[k] - ta[k]) * np.sum(wg * smooth_step(t / switch) / rr)
    N = a.size - 1
    ok = (i >= 0) & (i < N) & (j >= 0) & (j < N)
    i, j, Z = i[ok], j[ok], Z[ok]
    # merge duplicates (same cell)
    key = i.astype(np.int64) * (N + 1) + j
    order = np.argsort(key, kind="stable")
    key, i, j, Z = key[order], i[order], j[order], Z[order]
    uk, idx = np.unique(key, return_index=True)
    Zs = np.add.reduceat(Z, idx)
    return i[idx].astype(np.int64), j[idx].astype(np.int64), Zs, (ra, rb)

def row_crossings(wl, a, b, rmin):
    """For each row i (U = U_end - a_i), r* and b* of the worldline and j* with b_j* > b* > b_{j*+1}."""
    rstar = wl.solve_r(a, "a", rmin)
    bstar = wl.b(rstar)
    jstar = np.searchsorted(-b, -bstar, side="right") - 1
    return rstar, bstar, jstar.astype(np.int64)

@nb.njit(cache=True)
def _lagrange_extrap(xs, ys, x):
    n = xs.size
    acc = 0.0
    for k in range(n):
        L = 1.0
        for m in range(n):
            if m != k:
                L *= (x - xs[m]) / (xs[k] - xs[m])
        acc += L * ys[k]
    return acc

@nb.njit(cache=True, parallel=True)
def march_modes(ells, q, a, b, g0, g1, si, sj, sZ, bstar, jstar, nside):
    """Returns psi at the worldline for each row (left/right one-sided extrapolations)."""
    N = a.size - 1
    nl = ells.size
    outL = np.full((nl, N + 1), np.nan); outR = np.full((nl, N + 1), np.nan)
    nseg = si.size
    for il in nb.prange(nl):
        ell = ells[il]
        ll1 = ell * (ell + 1.0)
        srcfac = (2.0 * ell + 1.0) * 0.5 * q
        prev = np.zeros(N + 1); new = np.zeros(N + 1)
        ptr = 0
        xsL = np.empty(nside); ysL = np.empty(nside); xsR = np.empty(nside); ysR = np.empty(nside)
        for i in range(N):
            new[0] = 0.0
            for j in range(N):
                g = g0[i, j] + ll1 * g1[i, j]
                Z = 0.0
                if ptr < nseg and si[ptr] == i and sj[ptr] == j:
                    Z = srcfac * sZ[ptr]
                    ptr += 1
                S = prev[j]; E = new[j]; W = prev[j + 1]
                new[j + 1] = ((E + W) * (1.0 - g) - S * (1.0 + g) + Z) / (1.0 + g)
            # extraction on row i+1
            js = jstar[i + 1]
            if js - nside + 1 >= 0 and js + nside <= N:
                for k in range(nside):
                    xsL[k] = b[js - nside + 1 + k]; ysL[k] = new[js - nside + 1 + k]
                    xsR[k] = b[js + 1 + k]; ysR[k] = new[js + 1 + k]
                outL[il, i + 1] = _lagrange_extrap(xsL, ysL, bstar[i + 1])
                outR[il, i + 1] = _lagrange_extrap(xsR, ysR, bstar[i + 1])
            for j in range(N + 1):
                prev[j] = new[j]
    return outL, outR

def run(r0=6.0, rmin=0.005, N=2000, lmax=120, q=1.0, nside=4, switch=2.0, verbose=True):
    import time
    t0 = time.time()
    wl = Infaller(r0)
    a, b = build_grid(wl, rmin, N)
    g0, g1 = cell_coeffs(a, b, wl.U_end, wl.V_end)
    si, sj, sZ, segs = worldline_cells(wl, a, b, rmin, switch)
    rstar, bstar, jstar = row_crossings(wl, a, b, rmin)
    t1 = time.time()
    ells = np.arange(lmax + 1, dtype=np.float64)
    outL, outR = march_modes(ells, q, a, b, g0, g1, si, sj, sZ, bstar, jstar, nside)
    t2 = time.time()
    if verbose:
        print(f"r0={r0} rmin={rmin} N={N} lmax={lmax}: setup {t1-t0:.1f}s, march {t2-t1:.1f}s; "
              f"segments {si.size}, total Z check {sZ.sum():.12f} vs {SQ2*(np.sqrt(r0)-np.sqrt(rmin)):.12f}")
    return dict(rstar=rstar, psiL=outL, psiR=outR, ells=ells, tau_s=wl.tau_s(rstar),
                r0=r0, rmin=rmin, N=N)

if __name__ == "__main__":
    import sys
    res = run(r0=6.0, rmin=0.05, N=800, lmax=10)
    ok = np.isfinite(res["psiL"][0])
    rs = res["rstar"][ok]
    for l in [0, 1, 2, 5, 10]:
        pL = res["psiL"][l][ok]; pR = res["psiR"][l][ok]
        print(l, [(f"{r:.3f}", f"{x:+.6f}", f"{(x-y):+.1e}") for r, x, y in zip(rs[::120], pL[::120], pR[::120])])
