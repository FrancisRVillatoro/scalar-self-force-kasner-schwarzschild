r"""
Isotropic point of the family (p1, p2, p2) with p1 + 2 p2 = 1:  p1 = p2 = 1/3
(spatially flat FRW with a(T) = T^{1/3}, i.e. stiff fluid).  Then
Omega^2 = kappa^2 e^{4s/3} for every direction, and with t = (3 kappa/2) e^{2s/3}
the mode equation becomes the Lommel equation of order (mu, nu) = (1/2, 0):
    phi(T=1) = 9 pi (2/(3 kappa))^{3/2} S_{1/2,0}(3 kappa / 2).
Hence
    C_iso = (4/(3 pi)) \int_0^\infty [ t^{1/2} S_{1/2,0}(t) - 1 ] dt
          = (4/(3 pi)) M_cont[S_{1/2,0}](3/2),
with the Mellin transform of S_{mu,nu}
    M(s) = 2^{s+mu-2} G((s+nu)/2) G((s-nu)/2) G((1-mu-s)/2) G((1+mu+s)/2)
           / [ G((1-mu+nu)/2) G((1-mu-nu)/2) ],
which gives the closed form  C_iso = -(4/3) Gamma(3/4)^2 / Gamma(1/4)^2.
This script checks (i) the Mellin formula against direct quadrature at a
point of the fundamental strip, (ii) the closed form against direct
quadrature of the regularised integral, (iii) the production code.
"""
import mpmath as mp
import numpy as np

mp.mp.dps = 30

def mellin_S(s, mu, nu):
    G = mp.gamma
    return (mp.mpf(2)**(s + mu - 2) * G((s + nu) / 2) * G((s - nu) / 2) * G((1 - mu - s) / 2)
            * G((1 + mu + s) / 2) / (G((1 - mu + nu) / 2) * G((1 - mu - nu) / 2)))

def S(mu, nu, t):
    return mp.lommels2(mu, nu, t)

def asym_coeffs(mu, nu, K):
    c = [mp.mpf(1)]
    for k in range(1, K + 1):
        c.append(-c[-1] * ((mu - 2 * k + 1)**2 - nu**2))
    return c                                  # S ~ t^{mu-1} sum_k c_k t^{-2k}

def regularised_integral(mu, nu, s, T0=60, K=8):
    """int_0^inf t^{s-1} [S(t) - t^{mu-1}] dt for 1-mu < s < 3-mu (direct quadrature + asymptotic tail)."""
    f = lambda t: t**(s - 1) * (S(mu, nu, t) - t**(mu - 1))
    head = mp.quad(f, [0, 1, 4, 10, 20, 40, T0])
    c = asym_coeffs(mu, nu, K)
    tail = mp.mpf(0)
    for k in range(1, K + 1):                 # int_T0^inf t^{s-1} c_k t^{mu-1-2k} dt
        e = s + mu - 2 - 2 * k
        tail += c[k] * (-T0**(e + 1) / (e + 1))
    return head + tail

if __name__ == "__main__":
    mu, nu = mp.mpf(1) / 2, mp.mpf(0)
    # (i) Mellin formula inside the fundamental strip 0 < Re s < 1/2, and for another (mu, nu)
    for (mu_, nu_, s_) in [(mp.mpf(1) / 2, 0, mp.mpf(1) / 4), (mp.mpf(2), 0, mp.mpf(-1) / 2 + mp.mpf(1) / 10)]:
        lo = max(abs(nu_), -mu_ - 1)
        hi = 1 - mu_
        if not (lo < s_ < hi):
            continue
        direct = mp.quad(lambda t: t**(s_ - 1) * S(mu_, nu_, t), [0, 1, 10, 50, mp.inf])
        print(f"Mellin check mu={mp.nstr(mu_,4)} nu={nu_} s={mp.nstr(s_,4)}: quad {mp.nstr(direct, 15)}  formula {mp.nstr(mellin_S(s_, mu_, nu_), 15)}")
    # (ii) regularised integral at s = 3/2 vs closed form
    I_quad = regularised_integral(mu, nu, mp.mpf(3) / 2)
    I_form = mellin_S(mp.mpf(3) / 2, mu, nu)
    C_closed = -mp.mpf(4) / 3 * mp.gamma(mp.mpf(3) / 4)**2 / mp.gamma(mp.mpf(1) / 4)**2
    print(f"I = int_0^inf [t^(1/2) S_(1/2,0)(t) - 1] dt : quadrature {mp.nstr(I_quad, 18)}   Mellin {mp.nstr(I_form, 18)}")
    print(f"C_iso: from quadrature {mp.nstr(4 / (3 * mp.pi) * I_quad, 18)}   closed form -(4/3)G(3/4)^2/G(1/4)^2 = {mp.nstr(C_closed, 18)}")
    # (iii) production code: mode values vs exact Lommel, then the full 2D integral
    from fastmodes import batch_phi
    ks = np.array([1e-3, 1e-2, 0.1, 0.5, 1.0, 3.0, 10.0, 50.0])
    ex = np.array([float(9 * mp.pi * (2 / (3 * mp.mpf(k)))**mp.mpf(1.5) * S(mu, nu, 3 * mp.mpf(k) / 2)) for k in ks])
    for cc in (0.0, 0.5, 1.0):
        out, s0, st = batch_phi((ks * cc)**2, ks**2 * (1 - cc**2), 1 / 3, 1 / 3, 150.0, 8, 1e-12)
        print(f"modes c={cc}: max rel. error vs Lommel {np.max(np.abs(out - ex) / np.abs(ex)):.2e}")
    from compute_C import run
    C2d, parts, _ = run(1 / 3, 1 / 3, verbose=False)
    print(f"production 2D code at p1 = 1/3: C = {C2d:+.12f}   rel. diff to closed form {abs(C2d - float(C_closed)) / abs(float(C_closed)):.2e}")
