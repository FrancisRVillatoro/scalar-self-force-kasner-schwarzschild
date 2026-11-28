r"""
Mode-sum regularisation of the interior runs and comparison with C q / tau_s.

Phi^R = (1/r) sum_l [psi_l - 1]  with the tail handled by zero-sum Legendre
families B^(k)_l = Legendre components at theta = 0 of (2 - 2 cos(gamma))^{k/2},
k = 1, 3, 5 (these sum to zero over l because the functions vanish at gamma = 0).
"""
import sys, glob
import numpy as np
from scipy.special import gammaln, gamma, gammasgn
from scipy.interpolate import CubicSpline

def zero_sum_basis(L, s):
    """c_l = (2l+1)/2 * 2^s * int_{-1}^1 (1-x)^s P_l(x) dx, l = 0..L (s half-integer)."""
    l = np.arange(L + 1, dtype=float)
    # int (1-x)^s P_l = 2^{s+1} Gamma(s+1)^2 / (Gamma(s+l+2) Gamma(s-l+1))
    # 1/Gamma(s-l+1) via reflection: 1/Gamma(z) = Gamma(1-z) sin(pi z)/pi
    z = s - l + 1.0
    # 1/Gamma(z) = Gamma(1-z) sin(pi z)/pi, Gamma(1-z) = Gamma(l - s)
    lg = gammaln(l - s) - gammaln(s + l + 2)
    sgn = gammasgn(l - s) * np.sign(np.sin(np.pi * z))
    val = 2.0**(s + 1) * gamma(s + 1)**2 * sgn * np.exp(lg) * np.abs(np.sin(np.pi * z)) / np.pi
    # the closed form above is for (1+x)^s; (1-x)^s picks up (-1)^l
    return (2 * l + 1) / 2 * 2.0**s * val * (-1.0)**l

def regularised_sum(dpsi, ells, lfit=None, kmax=3, Lmax=None):
    """dpsi[l] = psi_l - 1.  Fit dpsi ~ sum_k d_k B^(2k-1)_l on l in [lfit, L]; return sum."""
    L = int(ells[-1]) if Lmax is None else Lmax
    dpsi = dpsi[:L + 1]
    if lfit is None:
        lfit = L // 2
    basis = [zero_sum_basis(L, (2 * k - 1) / 2) for k in range(1, kmax + 1)]
    Bm = np.array(basis).T  # (L+1, kmax)
    sel = np.arange(L + 1) >= lfit
    coef, *_ = np.linalg.lstsq(Bm[sel], dpsi[sel], rcond=None)
    resid = dpsi - Bm @ coef
    return np.sum(resid), coef, resid

if __name__ == "__main__":
    # sanity: zero-sum property and asymptotics of the basis
    for s in [0.5, 1.5, 2.5]:
        B = zero_sum_basis(4000, s)
        print(f"s={s}: sum_l B_l (l<=4000) = {B.sum():+.3e}, B_100*(2l-1)(2l+3) = {B[100]*199*203:+.6f}")
