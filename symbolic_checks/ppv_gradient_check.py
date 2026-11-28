"""Comparison of the singular field of Appendix B (Eq. PhiS_FNC) with Poisson, Pound and Vega,
Living Rev. Relativ. 14, 7 (2011), for a geodesic charge and minimal coupling (xi = 0).

PPV give the retarded field in Fermi normal coordinates, Eqs. (17.20)-(17.21), and the regular field on
the world line, Eqs. (17.40)-(17.41).  Their difference is the gradient of the singular field to order s^0:
  Phi^S_0 = O(s),
  Phi^S_a = -q w_a/s^2 - (1/3) q E_ab w^b + (1/6) q E_bc w^b w^c w_a
            + (1/12) q [R_00 - R_bc w^b w^c - R] w_a + (1/6) q R_ab w^b + O(s),
with E_ab = R_a0b0, R_00, R_ab frame components of the Ricci tensor, R = -R_00 + R_aa, and tr E = R_00.
Here we differentiate Phi^S = q/s + (q/4)(W delta_ab - W_ab) x^a x^b / s, W_ab = (2/3)E_ab - (1/3)R_ab,
and add the O(s^2) correction of the parallel-propagated spatial triad, e_a^b = delta + (1/6) R^b_cad x^c x^d,
which multiplies the Coulomb gradient and drops out by the antisymmetry of R_bcad in (b, c).
"""
import sympy as sp

x, y, z = sp.symbols('x y z', real=True)
X = [x, y, z]
q = sp.symbols('q', positive=True)
s = sp.sqrt(x**2 + y**2 + z**2)
dl = lambda i, j: 1 if i == j else 0

E = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f'E{min(i,j)}{max(i,j)}'))
Ric = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f'R{min(i,j)}{max(i,j)}'))
R00 = E.trace()                                   # R_00 = sum_a R_a0a0
Rs = -R00 + Ric.trace()                           # Ricci scalar

W = sp.Rational(2, 3) * E - Ric / 3
PhiS = q / s + q / 4 * sum((W.trace() * dl(a, b) - W[a, b]) * X[a] * X[b] for a in range(3) for b in range(3)) / s
grad = [sp.diff(PhiS, v) for v in X]

# spatial Riemann components from their contraction S_ab = R_cacb = R_ab + E_ab (3D identity)
S = Ric + E
Str = S.trace()
def Rsp(a, c, b, d):
    return (dl(a, b) * S[c, d] + dl(c, d) * S[a, b] - dl(a, d) * S[c, b] - dl(c, b) * S[a, d]
            - Str / 2 * (dl(a, b) * dl(c, d) - dl(a, d) * dl(c, b)))
coul = [-q * v / s**3 for v in X]
triad = [sum(coul[b] * sp.Rational(1, 6) * Rsp(b, c, a, d) * X[c] * X[d]
             for b in range(3) for c in range(3) for d in range(3)) for a in range(3)]
print('triad correction vanishes:', all(sp.simplify(t) == 0 for t in triad))

w = [v / s for v in X]
ppv = []
for a in range(3):
    t = -q * w[a] / s**2
    t += -sp.Rational(1, 3) * q * sum(E[a, b] * w[b] for b in range(3))
    t += sp.Rational(1, 6) * q * sum(E[b, c] * w[b] * w[c] for b in range(3) for c in range(3)) * w[a]
    t += sp.Rational(1, 12) * q * (R00 - sum(Ric[b, c] * w[b] * w[c] for b in range(3) for c in range(3)) - Rs) * w[a]
    t += sp.Rational(1, 6) * q * sum(Ric[a, b] * w[b] for b in range(3))
    ppv.append(t)
ok = all(sp.simplify(sp.expand((grad[a] + triad[a] - ppv[a]) * s**3)) == 0 for a in range(3))
print('gradient of Eq. (PhiS_FNC) equals PPV (17.21) - (17.41):', ok)
