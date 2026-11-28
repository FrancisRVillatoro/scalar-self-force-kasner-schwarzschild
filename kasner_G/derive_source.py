r"""
Symbolic derivation (SymPy) of the source of the adiabatic-remainder equation used in drag_core.py.
For the source 4 pi e^{lam s} and u = Omega^2 = Ea + Eb, Ea = A e^{a s}, Eb = B e^{b s}:
    phi_0 = 4 pi e^{lam s} / u,   phi_1 = -phi_0'' / u,   R = phi - phi_0 - phi_1,   R'' + u R = -phi_1'',
and h = e^{-lam s} phi_1'' / (4 pi) = N(Ea, Eb) / u^6 with N a homogeneous quartic.  The script derives N
and checks it against drag_core.h_coeffs at random parameters.
"""
import numpy as np
import sympy as sp
from drag_core import h_coeffs

s, A, B, a, b, lam = sp.symbols("s A B a b lam", real=True)
u = A * sp.exp(a * s) + B * sp.exp(b * s)
phi0 = sp.exp(lam * s) / u                 # per 4 pi
phi1 = -sp.diff(phi0, s, 2) / u
h = sp.exp(-lam * s) * sp.diff(phi1, s, 2)
Ea, Eb = sp.symbols("Ea Eb", positive=True)
N = sp.simplify(h * u**6)
N = sp.expand(sp.powsimp(sp.expand(N)).subs({A * sp.exp(a * s): Ea, B * sp.exp(b * s): Eb}))
N = sp.expand(N.subs({sp.exp(a * s): Ea / A, sp.exp(b * s): Eb / B}))
P = sp.Poly(N, Ea, Eb)
coef = {m: sp.factor(c) for m, c in zip(P.monoms(), P.coeffs())}
for m in sorted(coef, reverse=True):
    print(f"Ea^{m[0]} Eb^{m[1]}:  {coef[m]}")
rng = np.random.default_rng(0); worst = 0.0
for _ in range(200):
    av, bv, lv = rng.uniform(0, 3, 3)
    sym = [float(coef.get((4 - k, k), 0).subs({a: av, b: bv, lam: lv})) for k in range(5)]
    num = h_coeffs(av, bv, lv)
    worst = max(worst, float(np.max(np.abs(np.array(sym) - num)) / max(1.0, np.max(np.abs(num)))))
print(f"check against drag_core.h_coeffs: max relative difference {worst:.1e}")
