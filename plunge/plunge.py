r"""
Scalar charge q falling radially from rest at r0 into a Schwarzschild black hole (M = 1),
followed from the exterior through the horizon down to a small radius r_min.

Coordinates.  Offsets from the event where the worldline reaches r = 0,
    a = 4 - Uh,   b = v_end - v,   Uh = U exp(v_end/4),  U = -4 exp(-u/4)  (Kruskal),
so that the metric is  ds^2 = -(2/r) exp(-b/4 - r/2) da db + r^2 dOmega^2, regular across the
horizon (a = 4).  In the exterior a = 4 + 4 exp((v_end - u)/4).
    G := Uh/4 * exp(-b/4) = (1 - r/2) exp(r/2),   16 (1 - G) = h(r) := 16 [1 - (1 - r/2) e^{r/2}].

Modes.  r Phi(theta = 0) = sum_l psi_l, with psi_l -> q at the particle for the singular field.
Integrating  4 psi_{,Uh v} + W_l psi = (source)  over a null cell gives the second-order diamond scheme
    psi_N (1 + g) = (psi_E + psi_W)(1 - g) - psi_S (1 + g) + (2l+1)(q/2) Z,
    Z = \int_cell dtau / r,   g = (1/16) \int_cell W_l,
    W_l da db = (2/r) e^{-b/4 - r/2} [l(l+1)/r^2 + 2/r^3] da db = f [l(l+1)/r^2 + 2/r^3] du dv.
For fall from rest, r = (r0/2)(1 + cos eta), tau = K (eta + sin eta), K = sqrt(r0^3/8), and
dtau / r = sqrt(r0/2) d eta, so Z is exact.

Initial data (Barack and Burko 2000): the static solution of a charge held at r0, on the two null
lines through the release event,  r Phi_l = (2l+1) q sqrt(1 - 2/r0) r P_l(r_< - 1) Q_l(r_> - 1).
"""
import numpy as np
import numba as nb
from math import sqrt, log, exp, lgamma, pi, expm1, log1p

# ======================================================================= trajectory
_xg, _wg = np.polynomial.legendre.leggauss(40)


class FallFromRest:
    """Radial geodesic released from rest at r0 (M = 1)."""

    def __init__(self, r0, ntab=4000):
        self.r0 = r0
        self.E = sqrt(1.0 - 2.0 / r0)
        self.K = sqrt(r0**3 / 8.0)
        self.s2 = sqrt(2.0 / r0)
        # table of b(eta) = v_end - v(eta), dense near eta = pi (delta = pi - eta)
        d = np.concatenate([np.geomspace(1e-7, 0.5, ntab // 2, endpoint=False), np.linspace(0.5, pi, ntab // 2)])
        self.eta_tab = np.sort(pi - d)          # increasing, from 0 to pi - 1e-7
        self.eta_tab[0] = 0.0
        lo = self.eta_tab[:-1]; hi = self.eta_tab[1:]
        seg = self._int(lo, hi)
        # b(eta_k) = int_{eta_k}^{pi}; last table point: integrate to pi directly
        tail = self._int(np.array([self.eta_tab[-1]]), np.array([pi]))[0]
        self.b_tab = np.concatenate([np.cumsum(seg[::-1])[::-1] + tail, [tail]])
        self.v0 = self.rstar(r0)                # t0 = 0
        self.v_end = self.v0 + self.b_tab[0]
        self.tau_end = self.K * pi

    # ------------------------------------------------------------------ elementary functions
    def dvdeta(self, eta):
        c = np.cos(0.5 * eta); s = np.sin(0.5 * eta)
        return 2.0 * self.K * c**3 / (self.E * c + self.s2 * s)

    def _int(self, lo, hi):
        """int_lo^hi dv/deta, Gauss-Legendre with 40 nodes per interval (vectorized)."""
        lo = np.asarray(lo, float); hi = np.asarray(hi, float)
        m = 0.5 * (hi + lo); hw = 0.5 * (hi - lo)
        x = m[:, None] + hw[:, None] * _xg[None, :]
        return hw * (self.dvdeta(x) @ _wg)

    def r(self, eta):
        return self.r0 * np.cos(0.5 * np.asarray(eta))**2

    def rstar(self, r):
        r = np.asarray(r, float)
        return r + 2.0 * np.log(r / 2.0 - 1.0)

    def b(self, eta):
        """v_end - v(eta), accurate also for eta -> pi."""
        eta = np.atleast_1d(np.asarray(eta, float))
        k = np.searchsorted(self.eta_tab, eta, side="right")      # eta_tab[k-1] <= eta < eta_tab[k]
        k = np.clip(k, 1, self.eta_tab.size)
        out = np.empty_like(eta)
        last = k == self.eta_tab.size
        if np.any(last):
            out[last] = self._int(eta[last], np.full(last.sum(), pi))
        nl = ~last
        if np.any(nl):
            kk = k[nl]
            out[nl] = self.b_tab[kk] + self._int(eta[nl], self.eta_tab[kk])
        return out

    @staticmethod
    def hfun(r):
        """h(r) = 16 [1 - (1 - r/2) e^{r/2}] = 16 sum_{n>=2} (n-1) x^n/n!, x = r/2."""
        r = np.atleast_1d(np.asarray(r, float)); x = r / 2
        out = np.empty_like(x)
        sm = x < 0.3
        xs = x[sm]; acc = np.zeros_like(xs); term = xs * xs / 2.0
        for n in range(2, 40):
            acc += (n - 1) * term
            term = term * xs / (n + 1)
        out[sm] = 16 * acc
        xl = x[~sm]
        out[~sm] = 16 * (-np.expm1(xl) + xl * np.exp(xl))
        return out

    def a(self, eta):
        """4 - Uh along the worldline, accurate at both ends."""
        eta = np.atleast_1d(np.asarray(eta, float))
        b = self.b(eta); r = self.r(eta)
        out = np.empty_like(eta)
        ext = r > 2.0
        # exterior: a = 4 + 4 exp((v_end - u)/4),  u = v - 2 r*
        if np.any(ext):
            u = (self.v_end - b[ext]) - 2.0 * self.rstar(r[ext])
            out[ext] = 4.0 + 4.0 * np.exp((self.v_end - u) / 4.0)
        it = ~ext
        if np.any(it):
            bb = b[it]
            out[it] = 4.0 * (-np.expm1(bb / 4.0) + np.exp(bb / 4.0) * self.hfun(r[it]) / 16.0)
        return out

    def u(self, eta):
        """outgoing Eddington time (exterior only)."""
        eta = np.atleast_1d(np.asarray(eta, float))
        return (self.v_end - self.b(eta)) - 2.0 * self.rstar(self.r(eta))

    def tau(self, eta):
        eta = np.asarray(eta, float)
        return self.K * (eta + np.sin(eta))

    def tau_s(self, eta):
        """proper time left until r = 0."""
        d = pi - np.atleast_1d(np.asarray(eta, float))
        out = d - np.sin(d)
        sm = d < 1e-2
        ds = d[sm]
        out[sm] = ds**3 / 6 - ds**5 / 120 + ds**7 / 5040
        return self.K * out

    def velocities(self, eta):
        """u^v = dv/dtau, u^Uh = dUh/dtau, rdot = dr/dtau, Omega^2 (metric factor)."""
        eta = np.atleast_1d(np.asarray(eta, float))
        c = np.cos(0.5 * eta); s = np.sin(0.5 * eta)
        uv = c / (self.E * c + self.s2 * s)
        r = self.r(eta); b = self.b(eta)
        Om2 = (2.0 / r) * np.exp(-b / 4.0 - r / 2.0)
        uU = 1.0 / (Om2 * uv)
        rdot = -self.s2 * s / c
        return uv, uU, rdot, Om2

    # ------------------------------------------------------------------ inversions
    def eta_of(self, target, which):
        """eta such that b(eta) = target (which='b'), a(eta) = target ('a') or u(eta) = target ('u')."""
        target = np.atleast_1d(np.asarray(target, float))
        f = {"b": self.b, "a": self.a, "u": self.u}[which]
        sgn = 1.0 if which == "u" else -1.0           # u increases with eta; a, b decrease
        lo = np.zeros_like(target); hi = np.full_like(target, pi - 1e-12)
        for it in range(60):
            mid = 0.5 * (lo + hi)
            val = f(mid)
            go_up = (sgn * (val - target)) < 0         # need larger eta
            lo = np.where(go_up, mid, lo); hi = np.where(go_up, hi, mid)
        return 0.5 * (lo + hi)

    def eta_of_r(self, r):
        return 2.0 * np.arccos(np.sqrt(np.asarray(r, float) / self.r0))


def r_from_rstar_scalar(rs):
    """r(r*) for r > 2 (M = 1):  with y = r/2 - 1 and z = ln y,  e^z + z = c := r*/2 - 1."""
    c = rs / 2.0 - 1.0
    if c > 2.0:
        z = log(c - log(c))
    elif c > -30.0:
        z = c - 0.5 * exp(min(c, 0.0))
    else:
        z = c
    for _ in range(80):
        ez = exp(z)
        dz = (ez + z - c) / (ez + 1.0)
        z -= dz
        if abs(dz) < 1e-15 * max(1.0, abs(z)):
            break
    return 2.0 * (1.0 + exp(z))


r_from_rstar_nb = nb.njit(cache=True)(r_from_rstar_scalar)


@nb.njit(cache=True)
def r_of_d(d, rguess):
    """Solve h(r) = d by Newton, h(r) = 16 [1 - (1 - r/2) e^{r/2}], h' = 4 r e^{r/2}."""
    r = rguess
    if r <= 0.0 or r >= 2.0:
        r = sqrt(max(d, 1e-300) / 2.0)
        if r > 1.9:
            r = 1.9
    for it in range(100):
        x = 0.5 * r
        if x < 0.3:
            acc = 0.0; term = x * x / 2.0
            for n in range(2, 40):
                acc += (n - 1) * term
                term *= x / (n + 1)
            hh = 16.0 * acc
        else:
            hh = 16.0 * (-(exp(x) - 1.0) + x * exp(x))
        dh = 4.0 * r * exp(x)
        dr = (hh - d) / dh
        rn = r - dr
        if rn <= 0.0:
            rn = 0.5 * r
        if rn >= 2.0:
            rn = 0.5 * (r + 2.0)
        if abs(rn - r) < 1e-15 * r:
            r = rn
            break
        r = rn
    return r


@nb.njit(cache=True)
def r_at(a, b, rguess):
    """r at the point with offsets (a, b)."""
    if a > 4.0:
        # exterior: -G = (a/4 - 1) e^{-b/4} = e^{r*/2}
        rs = 2.0 * (log(a / 4.0 - 1.0) - b / 4.0)
        return r_from_rstar_nb(rs)
    d = 16.0 * (-expm1(-b / 4.0) + 0.25 * a * exp(-b / 4.0))      # 16 (1 - G) = h(r)
    return r_of_d(d, rguess)


# ======================================================================= grid
def build_grid(traj, h, r_min, a_geo=4.0, b_geo=4.0, eta_start=0.0, mode="full", N=None):
    """Node offsets.  mode='full': exterior log nodes (uniform in u), linear nodes in Uh up to the
    horizon, geometric nodes towards the end corner; v: uniform then geometric.
    mode='interior': geometric in both directions from the creation event (eta_start) to r_min (N nodes)."""
    eta_last = traj.eta_of_r(r_min)
    a_min = float(traj.a(eta_last)[0]); b_min = float(traj.b(eta_last)[0])
    if mode == "interior":
        a0 = float(traj.a(eta_start)[0]); b0 = float(traj.b(eta_start)[0])
        xi = np.arange(N + 1) / N
        a = a0 * np.exp(-np.log(a0 / a_min) * xi); b = b0 * np.exp(-np.log(b0 / b_min) * xi)
        a[0], a[-1], b[0], b[-1] = a0, a_min, b0, b_min
        return dict(a=a, b=b, u=np.full(a.size, np.nan), eta_last=eta_last, eta_start=eta_start)
    u0 = float(traj.u(0.0)[0]); vc = traj.v_end
    # log region: a = 4 + 4 exp((vc - u)/4) >= 8  <=>  u <= vc
    nlog = int(np.floor((vc - u0) / h)) + 1
    u = u0 + h * np.arange(nlog)
    a_log = 4.0 + 4.0 * np.exp((vc - u) / 4.0)
    a_log[0] = float(traj.a(0.0)[0])
    # linear region down to a_geo (horizon at a = 4)
    nlin = int(np.floor((a_log[-1] - a_geo) / h))
    a_lin = a_log[-1] - h * np.arange(1, nlin + 1)
    a_g0 = a_lin[-1] if nlin > 0 else a_log[-1]
    lam0 = -np.log(1.0 - h / a_g0)
    Ng = int(np.ceil(np.log(a_g0 / a_min) / lam0))
    a_geo_nodes = a_g0 * np.exp(-np.log(a_g0 / a_min) * np.arange(1, Ng + 1) / Ng)
    a_geo_nodes[-1] = a_min
    a = np.concatenate([a_log, a_lin, a_geo_nodes])
    uu = np.concatenate([u, np.full(nlin + Ng, np.nan)])
    # v: uniform then geometric
    b0 = float(traj.b(0.0)[0])
    nuni = int(np.floor((b0 - b_geo) / h)) + 1
    b_uni = b0 - h * np.arange(nuni)
    b_g0 = b_uni[-1]
    lam0 = -np.log(1.0 - h / b_g0)
    Ngb = int(np.ceil(np.log(b_g0 / b_min) / lam0))
    b_geo_nodes = b_g0 * np.exp(-np.log(b_g0 / b_min) * np.arange(1, Ngb + 1) / Ngb)
    b_geo_nodes[-1] = b_min
    b = np.concatenate([b_uni, b_geo_nodes])
    return dict(a=a, b=b, u=uu, eta_last=eta_last, eta_start=0.0)


def zero_sum_basis(L, s):
    """Legendre coefficients at theta = 0 of (2 - 2 cos gamma)^s, l = 0..L (s half-integer); zero sum."""
    from scipy.special import gammaln, gamma, gammasgn
    l = np.arange(L + 1, dtype=float)
    z = s - l + 1.0
    lg = gammaln(l - s) - gammaln(s + l + 2)
    sgn = gammasgn(l - s) * np.sign(np.sin(np.pi * z))
    val = 2.0**(s + 1) * gamma(s + 1)**2 * sgn * np.exp(lg) * np.abs(np.sin(np.pi * z)) / np.pi
    return (2 * l + 1) / 2 * 2.0**s * val * (-1.0)**l


def smooth_step(x):
    x = np.asarray(x, float)
    out = np.zeros_like(x); out[x >= 1] = 1.0
    m = (x > 0) & (x < 1); xm = x[m]
    f = np.exp(-1.0 / xm); g = np.exp(-1.0 / (1.0 - xm))
    out[m] = f / (f + g)
    return out


def worldline_segments(traj, grid, switch_tau=0.0):
    """Worldline pieces inside cells: (i, j, Z) sorted by (j, i).  Z = int dtau/r (times the switch-on
    factor S((tau - tau_start)/switch_tau) if switch_tau > 0)."""
    a, b, uu = grid["a"], grid["b"], grid["u"]
    e0, e1 = grid["eta_start"], grid["eta_last"]
    islog = np.isfinite(uu)
    eta_a = np.empty(a.size - 2)
    inner = np.arange(1, a.size - 1)
    lg = islog[inner]
    if np.any(lg):
        eta_a[lg] = traj.eta_of(uu[inner][lg], "u")
    if np.any(~lg):
        eta_a[~lg] = traj.eta_of(a[inner][~lg], "a")
    eta_b = traj.eta_of(b[1:-1], "b")
    etas = np.unique(np.concatenate([[e0, e1], eta_a, eta_b]))
    etas = etas[(etas >= e0) & (etas <= e1)]
    lo, hi = etas[:-1], etas[1:]
    keep = hi - lo > 1e-15
    lo, hi = lo[keep], hi[keep]
    mid = 0.5 * (lo + hi)
    am = traj.a(mid); bm = traj.b(mid)
    i = np.searchsorted(-a, -am, side="right") - 1
    j = np.searchsorted(-b, -bm, side="right") - 1
    fac = sqrt(traj.r0 / 2.0)
    Z = fac * (hi - lo)
    if switch_tau > 0.0:
        t0 = traj.tau(e0)
        x, w = np.polynomial.legendre.leggauss(16)
        tl = traj.tau(lo); th = traj.tau(hi)
        sel = np.where(tl - t0 < switch_tau)[0]
        for k in sel:
            ee = 0.5 * (hi[k] - lo[k]) * x + 0.5 * (hi[k] + lo[k])
            Z[k] = fac * 0.5 * (hi[k] - lo[k]) * np.sum(w * smooth_step((traj.tau(ee) - t0) / switch_tau))
    NU, NV = a.size - 1, b.size - 1
    ok = (i >= 0) & (i < NU) & (j >= 0) & (j < NV)
    i, j, Z = i[ok], j[ok], Z[ok]
    key = j.astype(np.int64) * (NU + 1) + i
    order = np.argsort(key, kind="stable")
    key, i, j, Z = key[order], i[order], j[order], Z[order]
    uk, idx = np.unique(key, return_index=True)
    Zs = np.add.reduceat(Z, idx)
    return i[idx].astype(np.int64), j[idx].astype(np.int64), Zs


def line_crossings(traj, grid):
    """For every v-line j: eta of the particle, its offset a_p and the index i* (a_{i*} >= a_p > a_{i*+1})."""
    a, b = grid["a"], grid["b"]
    eta = traj.eta_of(b, "b")
    eta[0] = grid["eta_start"]; eta[-1] = grid["eta_last"]
    ap = traj.a(eta)
    istar = np.searchsorted(-a, -ap, side="right") - 1
    return eta, ap, istar.astype(np.int64)


# ======================================================================= static initial data
@nb.njit(cache=True)
def legendre_P_all(L, x):
    P = np.empty(L + 1)
    P[0] = 1.0
    if L >= 1:
        P[1] = x
    for n in range(1, L):
        P[n + 1] = ((2 * n + 1) * x * P[n] - n * P[n - 1]) / (n + 1)
    return P


@nb.njit(cache=True)
def legendre_Q(l, x):
    """Q_l(x), x > 1, hypergeometric series in 1/x^2 (fast for x >~ 3)."""
    z = 1.0 / (x * x)
    lp = lgamma(l + 1.0) - lgamma(l + 1.5) + 0.5 * log(pi) - (l + 1.0) * log(2.0 * x)
    term = 1.0; s = 1.0
    for k in range(0, 400):
        term *= ((l + 1.0) / 2.0 + k) * ((l + 2.0) / 2.0 + k) / ((l + 1.5 + k) * (k + 1.0)) * z
        s += term
        if abs(term) < 1e-17 * abs(s):
            break
    return exp(lp) * s


def static_psi(L, r, r0, q=1.0):
    """r Phi_l of a charge held at r0 (all l <= L), for an array of radii r (shape (L+1, nr))."""
    r = np.atleast_1d(np.asarray(r, float))
    F0 = 1.0 - 2.0 / r0
    x0 = r0 - 1.0
    P0 = legendre_P_all(L, x0)
    Q0 = np.array([legendre_Q(l, x0) for l in range(L + 1)])
    out = np.empty((L + 1, r.size))
    for k, rr in enumerate(r):
        x = rr - 1.0
        if rr <= r0:
            Px = legendre_P_all(L, x)
            prod = Px * Q0
        else:
            Qx = np.array([legendre_Q(l, x) for l in range(L + 1)])
            prod = P0 * Qx
        out[:, k] = (2 * np.arange(L + 1) + 1) * q * sqrt(F0) * rr * prod
    return out


# ======================================================================= solver
@nb.njit(cache=True)
def _line_geometry(a, uu, vc, bj, bj1, g0, g1, rbuf):
    """Potential coefficients g = g0 + l(l+1) g1 of every cell between the v-lines b_j and b_{j+1}."""
    NU = a.size - 1
    bm = 0.5 * (bj + bj1); db = bj - bj1
    vm = vc - bm
    rg = 1.0
    for i in range(NU):
        if uu[i] == uu[i] and uu[i + 1] == uu[i + 1]:            # both nodes in the log region
            um = 0.5 * (uu[i] + uu[i + 1]); du = uu[i + 1] - uu[i]
            r = r_from_rstar_nb(0.5 * (vm - um))
            f = 1.0 - 2.0 / r
            g1[i] = f * du * db / (16.0 * r * r)
            g0[i] = f * du * db / (8.0 * r**3)
        else:
            am = 0.5 * (a[i] + a[i + 1]); da = a[i] - a[i + 1]
            r = r_at(am, bm, rg)
            rg = r
            ex = exp(-bm / 4.0 - r / 2.0)
            g1[i] = da * db * ex / (8.0 * r**3)
            g0[i] = da * db * ex / (4.0 * r**4)
        rbuf[i] = r


@nb.njit(cache=True)
def _lag_val_der(xs, ys, x):
    """value and first derivative at x of the Lagrange polynomial through (xs, ys)."""
    n = xs.size
    val = 0.0; der = 0.0
    for k in range(n):
        L = 1.0
        for m in range(n):
            if m != k:
                L *= (x - xs[m]) / (xs[k] - xs[m])
        dL = 0.0
        for p in range(n):
            if p == k:
                continue
            t = 1.0 / (xs[k] - xs[p])
            for m in range(n):
                if m != k and m != p:
                    t *= (x - xs[m]) / (xs[k] - xs[m])
            dL += t
        val += L * ys[k]; der += dL * ys[k]
    return val, der


@nb.njit(cache=True, parallel=True)
def march(ells, q, a, b, uu, vc, seg_i, seg_j, seg_Z, init_row, init_col, ap, istar, jstar_col, ilo, ihi, nside):
    """March over v-lines.  init_row[l, i]: data on the first v-line (j = 0); init_col[l, j]: data on
    the first Uh-line (i = 0).
    Line extraction (v-line j, particle at a = ap[j]):  plus side = larger a (nodes i <= istar[j]),
    minus side = smaller a.  Values and a-derivatives of psi_l (one-sided Lagrange fits).
    Column buffer: for every Uh-line i, psi_l on the 2*nside v-lines around its crossing line
    jstar_col[i] (lines jstar-nside+1 ... jstar+nside), used afterwards for b-derivatives."""
    NU = a.size - 1; NV = b.size - 1; nl = ells.size
    prev = init_row.copy()
    new = np.zeros((nl, NU + 1))
    g0 = np.empty(NU); g1 = np.empty(NU); rbuf = np.empty(NU)
    vP = np.full((nl, NV + 1), np.nan); vM = np.full((nl, NV + 1), np.nan)
    dP = np.full((nl, NV + 1), np.nan); dM = np.full((nl, NV + 1), np.nan)
    cbuf = np.full((nl, NU + 1, 2 * nside), np.nan)
    # store the first line in the column buffer
    for i in range(ilo[0], ihi[0] + 1):
        m = 0 - (jstar_col[i] - nside + 1)
        if m >= 0 and m < 2 * nside:
            for il in range(nl):
                cbuf[il, i, m] = prev[il, i]
    ptr = 0; nseg = seg_i.size
    for j in range(NV):
        bm = 0.5 * (b[j] + b[j + 1]); db = b[j] - b[j + 1]
        vm = vc - bm
        for i in nb.prange(NU):
            if uu[i] == uu[i] and uu[i + 1] == uu[i + 1]:            # both nodes in the log region
                um = 0.5 * (uu[i] + uu[i + 1]); du = uu[i + 1] - uu[i]
                r = r_from_rstar_nb(0.5 * (vm - um))
                f = 1.0 - 2.0 / r
                g1[i] = f * du * db / (16.0 * r * r)
                g0[i] = f * du * db / (8.0 * r**3)
            else:
                am = 0.5 * (a[i] + a[i + 1]); da = a[i] - a[i + 1]
                r = r_at(am, bm, 1.0)
                ex = exp(-bm / 4.0 - r / 2.0)
                g1[i] = da * db * ex / (8.0 * r**3)
                g0[i] = da * db * ex / (4.0 * r**4)
            rbuf[i] = r
        p0 = ptr
        while ptr < nseg and seg_j[ptr] == j:
            ptr += 1
        js = j + 1
        ist = istar[js]
        doext = (ist - nside + 1 >= 0) and (ist + nside <= NU)
        i_lo = ilo[js]; i_hi = ihi[js]
        for il in nb.prange(nl):
            ell = ells[il]
            ll1 = ell * (ell + 1.0)
            srcfac = (2.0 * ell + 1.0) * 0.5 * q
            new[il, 0] = init_col[il, j + 1]
            k = p0
            for i in range(NU):
                g = g0[i] + ll1 * g1[i]
                Z = 0.0
                if k < ptr and seg_i[k] == i:
                    Z = srcfac * seg_Z[k]
                    k += 1
                new[il, i + 1] = ((new[il, i] + prev[il, i + 1]) * (1.0 - g) - prev[il, i] * (1.0 + g) + Z) / (1.0 + g)
            if doext:
                xs = np.empty(nside); ys = np.empty(nside)
                for m in range(nside):
                    xs[m] = a[ist - m] - ap[js]; ys[m] = new[il, ist - m]
                v1, d1 = _lag_val_der(xs, ys, 0.0)
                vP[il, js] = v1; dP[il, js] = d1
                for m in range(nside):
                    xs[m] = a[ist + 1 + m] - ap[js]; ys[m] = new[il, ist + 1 + m]
                v2, d2 = _lag_val_der(xs, ys, 0.0)
                vM[il, js] = v2; dM[il, js] = d2
            for i in range(i_lo, i_hi + 1):
                m = js - (jstar_col[i] - nside + 1)
                if m >= 0 and m < 2 * nside:
                    cbuf[il, i, m] = new[il, i]
            for i in range(NU + 1):
                prev[il, i] = new[il, i]
    return vP, vM, dP, dM, cbuf


@nb.njit(cache=True, parallel=True)
def column_extract(cbuf, b, bp_col, jstar_col, nside):
    """From the column buffers: one-sided values and b-derivatives of psi_l at the particle on every
    Uh-line.  Plus side = smaller b (later v-lines, j > jstar), minus side = larger b."""
    nl, NUp1, _ = cbuf.shape
    NV = b.size - 1
    cP = np.full((nl, NUp1), np.nan); cM = np.full((nl, NUp1), np.nan)
    cdP = np.full((nl, NUp1), np.nan); cdM = np.full((nl, NUp1), np.nan)
    for il in nb.prange(nl):
        xs = np.empty(nside); ys = np.empty(nside)
        for i in range(NUp1):
            js = jstar_col[i]
            if js - nside + 1 < 0 or js + nside > NV:
                continue
            ok = True
            for m in range(2 * nside):
                if cbuf[il, i, m] != cbuf[il, i, m]:
                    ok = False
            if not ok:
                continue
            for m in range(nside):              # plus: lines js+1 ... js+nside
                xs[m] = b[js + 1 + m] - bp_col[i]; ys[m] = cbuf[il, i, nside + m]
            v1, d1 = _lag_val_der(xs, ys, 0.0)
            cP[il, i] = v1; cdP[il, i] = d1
            for m in range(nside):              # minus: lines js ... js-nside+1
                xs[m] = b[js - m] - bp_col[i]; ys[m] = cbuf[il, i, nside - 1 - m]
            v2, d2 = _lag_val_der(xs, ys, 0.0)
            cM[il, i] = v2; cdM[il, i] = d2
    return cP, cM, cdP, cdM


def column_crossings(traj, grid, nside):
    """eta, b_p and the line index jstar (b_{j*} >= b_p > b_{j*+1}) of the particle on every Uh-line,
    and for every v-line js the range of Uh-lines whose buffer window contains js."""
    a, b, uu = grid["a"], grid["b"], grid["u"]
    islog = np.isfinite(uu)
    eta = np.empty(a.size)
    if np.any(islog):
        eta[islog] = traj.eta_of(uu[islog], "u")
    if np.any(~islog):
        eta[~islog] = traj.eta_of(a[~islog], "a")
    eta[0] = grid["eta_start"]; eta[-1] = grid["eta_last"]
    bp = traj.b(eta)
    jstar = np.searchsorted(-b, -bp, side="right") - 1
    jstar = np.clip(jstar, 0, b.size - 1).astype(np.int64)
    NV = b.size - 1
    js = np.arange(NV + 1)
    ilo = np.searchsorted(jstar, js - nside, side="left").astype(np.int64)
    ihi = (np.searchsorted(jstar, js + nside - 1, side="right") - 1).astype(np.int64)
    return eta, bp, jstar, ilo, ihi


def node_radii(grid, which):
    """r at the nodes of the first v-line (which='row') or of the first Uh-line (which='col')."""
    a, b, uu = grid["a"], grid["b"], grid["u"]
    if which == "row":
        return np.array([r_at(ai, b[0], 1.0) for ai in a])
    return np.array([r_at(a[0], bj, 1.0) for bj in b])
