r"""
Exact Kasner modes off the axes of k-space for the Schwarzschild exponents (p1, p2, p3) = (-1/3, 2/3, 2/3).

With s = ln T and u = e^{2s/3}, the mode equation phi_ss + Omega^2 phi = 4 pi e^{lam s},
Omega^2 = A e^{8s/3} + B e^{2s/3} (A = k_z^2, B = k_perp^2), becomes

    u^2 phi_uu + u phi_u + (9/4)(A u^4 + B u) phi = 9 pi u^{3 lam/2}.

Its Frobenius solutions at u = 0, which converge for every u, are
    phi_reg = sum a_n u^n,                         n^2 a_n = -(9/4)(B a_{n-1} + A a_{n-4}),  a_0 = 1,
    phi_log = phi_reg ln u + sum b_n u^n,         n^2 b_n = -(9/4)(B b_{n-1} + A b_{n-4}) - 2 n a_n,  b_0 = 0,
    phi_par = sum p_n u^{n+mu}, mu = 3 lam/2,     (n+mu)^2 p_n = -(9/4)(B p_{n-1} + A p_{n-4}) + 9 pi delta_{n0}.
phi_reg is the biconfluent Heun solution e^{-x^2/2} HeunB(0,0,0,delta,x), x = (3 k_z/4)^{1/2} (1+i) u,
delta = -9 k_perp^2 / [2 (3 k_z/4)^{1/2} (1+i)] (Petersen, Math. Phys. Anal. Geom. 19, 26 (2016), Theorem 2, with the sign of the exponent corrected).

The adiabatic mode (no free oscillations in the past) is fixed by matching phi_par + C1 phi_reg + C2 phi_log
to the adiabatic series at the point s1 where Omega = Omega_match, with the series evaluated by exact
Taylor-jet arithmetic and summed to its smallest term. Everything runs in mpmath at a precision set from
the largest term of the power series at u1 = e^{2 s1/3}.
"""
import mpmath as mp

NINE4 = mp.mpf(9) / 4          # exact in binary


def _q(lam):
    """a rational exponent (fractions.Fraction or int) as an mpf at the current precision."""
    from fractions import Fraction
    f = Fraction(lam)
    return mp.mpf(f.numerator) / f.denominator


def _frob(A, B, u, mu, kind, eps):
    """Sum of the Frobenius series of the given kind at u. Returns (S, T) with T = u dS/du, and the
    largest term (for the precision bookkeeping). kind: 'reg', 'log' (returns the b-part and the reg part
    together), 'par'."""
    lnu = mp.log(u)
    if kind == "par":
        c = [NINE4 * 0] * 4                              # c_{n-4..n-1}
        p0 = 9 * mp.pi / mu**2
        S = mp.mpf(0); T = mp.mpf(0); un = u**mu; big = mp.mpf(0)
        n = 0; quiet = 0; cn = p0
        while True:
            if n > 0:
                cn = -NINE4 * (B * c[3] + A * c[0]) / (n + mu)**2
            term = cn * un
            S += term; T += (n + mu) * term
            at = abs(term); big = max(big, at)
            quiet = quiet + 1 if at <= eps * big else 0
            if quiet >= 8 and n > 20:
                break
            c = [c[1], c[2], c[3], cn]
            un *= u; n += 1
        return S, T, big
    # regular (and logarithmic) series
    a = [mp.mpf(0)] * 4; bq = [mp.mpf(0)] * 4
    Sa = mp.mpf(0); Ta = mp.mpf(0); Sb = mp.mpf(0); Tb = mp.mpf(0)
    un = mp.mpf(1); big = mp.mpf(0); n = 0; quiet = 0
    while True:
        if n == 0:
            an = mp.mpf(1); bn = mp.mpf(0)
        else:
            an = -NINE4 * (B * a[3] + A * a[0]) / n**2
            bn = (-NINE4 * (B * bq[3] + A * bq[0]) - 2 * n * an) / n**2
        ta = an * un; tb = bn * un
        Sa += ta; Ta += n * ta; Sb += tb; Tb += n * tb
        at = max(abs(ta), abs(tb)); big = max(big, at)
        quiet = quiet + 1 if at <= eps * big else 0
        if quiet >= 8 and n > 20:
            break
        a = [a[1], a[2], a[3], an]; bq = [bq[1], bq[2], bq[3], bn]
        un *= u; n += 1
    if kind == "reg":
        return Sa, Ta, big
    # phi_log = phi_reg ln u + Sb ; u d/du = Ta ln u + Sa + Tb
    return Sa * lnu + Sb, Ta * lnu + Sa + Tb, big


def homogeneous_and_particular(A, B, lam, s, dps):
    """phi_reg, phi_log, phi_par and their s-derivatives at s, at dps digits."""
    with mp.workdps(dps):
        u = mp.exp(2 * mp.mpf(s) / 3)
        eps = mp.mpf(10) ** (-dps - 5)
        mu = 3 * _q(lam) / 2
        r = _frob(A, B, u, 0, "reg", eps)
        l = _frob(A, B, u, 0, "log", eps)
        p = _frob(A, B, u, mu, "par", eps)
        two3 = mp.mpf(2) / 3
        return dict(reg=(r[0], two3 * r[1]), log=(l[0], two3 * l[1]), par=(p[0], two3 * p[1]),
                    big=max(r[2], l[2], p[2]))


# ------------------------------------------------------------------------------- adiabatic series
def _smul(x, y):
    K = len(x) - 1
    return [mp.fsum(x[j] * y[k - j] for j in range(k + 1)) for k in range(K + 1)]


def _sinv(w):
    K = len(w) - 1
    r = [1 / w[0]]
    for k in range(1, K + 1):
        r.append(-mp.fsum(w[j] * r[k - j] for j in range(1, k + 1)) * r[0])
    return r


def _sd2(x):
    K = len(x) - 1
    return [(k + 2) * (k + 1) * x[k + 2] for k in range(K - 1)] + [mp.mpf(0), mp.mpf(0)]


def adiabatic(A, B, lam, s1, J=40, dps=80):
    """Value and s-derivative at s1 of the adiabatic series for the source 4 pi e^{lam s}, summed to its
    smallest term (at most J+1 terms); returns (phi, dphi, terms) with terms the list of |phi_j(s1)|."""
    with mp.workdps(dps):
        a = mp.mpf(8) / 3; b = mp.mpf(2) / 3
        s1 = mp.mpf(s1); lam = _q(lam)
        K = 2 * J + 1
        fac = [mp.factorial(k) for k in range(K + 1)]
        W = [A * mp.exp(a * s1) * a**k / fac[k] + B * mp.exp(b * s1) * b**k / fac[k] for k in range(K + 1)]
        E = [mp.exp(lam * s1) * lam**k / fac[k] for k in range(K + 1)]
        R = _sinv(W)
        phi = [4 * mp.pi * v for v in _smul(E, R)]
        val = mp.mpf(0); der = mp.mpf(0); terms = []; last = mp.inf
        for j in range(J + 1):
            t0, t1 = phi[0], phi[1]
            size = abs(t0) + abs(t1) / mp.sqrt(W[0])
            if size > last:
                break
            val += t0; der += t1; terms.append(size); last = size
            phi = [-v for v in _smul(_sd2(phi), R)]
        return val, der, terms


def start_point(A, B, Omega):
    """s >= 0 with A e^{8s/3} + B e^{2s/3} = Omega^2 (mpmath root)."""
    f = lambda s: mp.log(A * mp.exp(8 * s / 3) + B * mp.exp(2 * s / 3)) - 2 * mp.log(Omega)
    lo = mp.mpf(0); hi = mp.mpf(1)
    while f(hi) < 0:
        hi *= 2
    for _ in range(200):                                   # bisection, monotonic f
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < mp.mpf(10) ** (-(mp.mp.dps - 3)):
            break
    return (lo + hi) / 2


def exact_mode(A, B, lam, Omega_match=400, extra_digits=40, J=40):
    """Exact adiabatic mode phi(0), phi_s(0) for the source 4 pi e^{lam s}; also the remainder
    R(0) = phi(0) - phi_0(0) - phi_1(0) and diagnostics (Wronskian, precision, smallest series term)."""
    with mp.workdps(30):
        A = mp.mpf(A); B = mp.mpf(B)
        s1 = start_point(A, B, mp.mpf(Omega_match))
    # precision from the largest term at u1 (a first pass at modest precision)
    probe = homogeneous_and_particular(A, B, lam, s1, 30)
    dps = int(max(0, mp.log10(probe["big"]))) + extra_digits
    H = homogeneous_and_particular(A, B, lam, s1, dps)
    phi1, dphi1, terms = adiabatic(A, B, lam, s1, J=J, dps=max(80, extra_digits + 40))
    with mp.workdps(dps):
        (r, rp), (l, lp), (p, pp) = H["reg"], H["log"], H["par"]
        W = r * lp - l * rp                                    # = 2/3 exactly
        f0 = phi1 - p; f1 = dphi1 - pp
        C1 = (f0 * lp - l * f1) / W
        C2 = (r * f1 - f0 * rp) / W
        H0 = homogeneous_and_particular(A, B, lam, 0, dps)
        (r0, r0p), (l0, l0p), (p0, p0p) = H0["reg"], H0["log"], H0["par"]
        phi0 = p0 + C1 * r0 + C2 * l0
        dphi0 = p0p + C1 * r0p + C2 * l0p
        g01 = _first_two(A, B, lam, dps)                      # phi_0(0) + phi_1(0)
        rem = phi0 - g01
        return dict(phi=phi0, dphi=dphi0, rem=rem, wronskian_err=abs(W - mp.mpf(2) / 3), dps=dps,
                    s1=s1, series_last=terms[-1] / terms[0], nterms=len(terms))


def _first_two(A, B, lam, dps):
    """phi_0(0) + phi_1(0) of the adiabatic series."""
    with mp.workdps(dps):
        a = mp.mpf(8) / 3; b = mp.mpf(2) / 3
        lam = _q(lam)
        K = 3
        fac = [mp.factorial(k) for k in range(K + 1)]
        W = [A * a**k / fac[k] + B * b**k / fac[k] for k in range(K + 1)]
        E = [lam**k / fac[k] for k in range(K + 1)]
        R = _sinv(W)
        phi0 = [4 * mp.pi * v for v in _smul(E, R)]
        phi1 = [-v for v in _smul(_sd2(phi0), R)]
        return phi0[0] + phi1[0]


def heunB0(delta, x, eps):
    """HeunB(0,0,0,delta,x): x y'' + (1 - 2x^2) y' - (2x + delta/2) y = 0, y(0) = 1."""
    c_prev, c = mp.mpc(0), mp.mpc(1)
    S = c; xn = mp.mpc(1); m = 0; big = abs(S); quiet = 0
    while True:
        c_next = (delta / 2 * c + 2 * m * c_prev) / (m + 1)**2
        xn *= x; t = c_next * xn; S += t
        big = max(big, abs(t)); quiet = quiet + 1 if abs(t) <= eps * big else 0
        if quiet >= 6 and m > 20:
            return S
        c_prev, c = c, c_next; m += 1
