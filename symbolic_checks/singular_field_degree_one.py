"""Symbolic check of the singular field of a geodesic scalar charge to first
order in the distance, in Fermi normal coordinates (Appendix on G).

Checks:
 1. With g_tt = -1 - E_ab x^a x^b, g_ta = -(2/3) R_tbac x^b x^c and
    g_ab = delta_ab - (1/3) R_acbd x^c x^d (first order in the curvature),
    the wave operator acting on the static field q/s gives, away from s = 0,
    -q W_ab x^a x^b / s^3, with W_ab = E_ab - S_ab/3 and S_ab = R_cacb.
    g_ta enters only at second order and drops out.
 2. Phi_1 = (q/4)(W delta_ab - W_ab) x^a x^b / s satisfies
    flat Laplacian(Phi_1) = q W_ab x^a x^b / s^3 for any symmetric W.
 3. Vacuum (S = E, E traceless): Phi_1 = -(q/6) E_ab x^a x^b / s.
 4. de Sitter static patch: Phi_1 = -(5/6) q H^2 s, the degree-one term of
    the static spherically symmetric solution about the charge.
"""
import sympy as sp

x, y, z = sp.symbols('x y z', real=True)
X = [x, y, z]
q, H = sp.symbols('q H', positive=True)
r2 = x**2 + y**2 + z**2
s = sp.sqrt(r2)
dl = lambda i, j: 1 if i == j else 0

E = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f'E{min(i,j)}{max(i,j)}'))
S = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f'S{min(i,j)}{max(i,j)}'))
Str = S.trace()


def Rsp(a, c, b, d):
    """Spatial Riemann components R_acbd, built from their contraction S."""
    return (dl(a, b)*S[c, d] + dl(c, d)*S[a, b] - dl(a, d)*S[c, b]
            - dl(c, b)*S[a, d] - Str/2*(dl(a, b)*dl(c, d) - dl(a, d)*dl(c, b)))


for a in range(3):
    for b in range(3):
        assert sp.expand(sum(Rsp(c, a, c, b) for c in range(3)) - S[a, b]) == 0

# first-order metric perturbation h (spatial block and tt component)
h_tt = -sum(E[a, b]*X[a]*X[b] for a in range(3) for b in range(3))
h = sp.Matrix(3, 3, lambda a, b: -sp.Rational(1, 3)*sum(
    Rsp(a, c, b, d)*X[c]*X[d] for c in range(3) for d in range(3)))
# first order: g^ab = delta - h_ab, sqrt(-g) = 1 + (tr h - h_tt)/2
sig = (h.trace() - h_tt)/2
grad0 = [-q*v/s**3 for v in X]                        # gradient of q/s
flux = [sum((-h[a, b] + sig*dl(a, b))*grad0[b] for b in range(3)) for a in range(3)]
box1 = sum(sp.diff(flux[a], X[a]) for a in range(3))   # first-order part, s != 0

W = E - S/3
target = -q*sum(W[a, b]*X[a]*X[b] for a in range(3) for b in range(3))/s**3
diff1 = sp.expand(sp.powsimp(sp.expand((box1 - target)*s**5)))
diff1 = sp.expand(diff1.subs(s**2, r2))
print('check 1 (operator on q/s):', sp.simplify(diff1) == 0)

# check 2: particular solution for a general symmetric W
Wg = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f'W{min(i,j)}{max(i,j)}'))
Phi1 = q/4*sum((Wg.trace()*dl(a, b) - Wg[a, b])*X[a]*X[b]
               for a in range(3) for b in range(3))/s
lap = sum(sp.diff(Phi1, v, 2) for v in X)
rhs = q*sum(Wg[a, b]*X[a]*X[b] for a in range(3) for b in range(3))/s**3
print('check 2 (Laplacian of Phi_1):', sp.simplify((lap - rhs)*s**3) == 0)

# check 3: vacuum, S = E with E traceless
Evac = {E[2, 2]: -E[0, 0] - E[1, 1]}
Wvac = (E - E/3).subs(Evac)
Phi1vac = q/4*sum((Wvac.trace()*dl(a, b) - Wvac[a, b])*X[a]*X[b]
                  for a in range(3) for b in range(3))/s
tidal = -q/6*sum(E.subs(Evac)[a, b]*X[a]*X[b] for a in range(3) for b in range(3))/s
print('check 3 (vacuum tidal term):', sp.simplify((Phi1vac - tidal)*s) == 0)

# check 4: de Sitter, R_{mu nu rho sigma} = H^2 (g_{mu rho} g_{nu sigma} - ...)
EdS = -H**2*sp.eye(3)          # R_tatb = H^2 g_tt g_ab
SdS = 2*H**2*sp.eye(3)         # R_cacb = H^2 (3 delta_ab - delta_ab)
WdS = EdS - SdS/3
Phi1dS = sp.simplify(q/4*sum((WdS.trace()*dl(a, b) - WdS[a, b])*X[a]*X[b]
                             for a in range(3) for b in range(3))/s)
print('  de Sitter Phi_1 =', Phi1dS)
rho, sv = sp.symbols('rho s', positive=True)
Phistat = q/rho - q*H*sp.atanh(H*rho)     # rho^2 (1 - H^2 rho^2) Phi' = -q
assert sp.simplify(sp.diff(rho**2*(1 - H**2*rho**2)*sp.diff(Phistat, rho), rho)) == 0
ser = sp.series(Phistat.subs(rho, sp.sin(H*sv)/H), sv, 0, 3).removeO()
print('  static field about the charge:', sp.expand(ser))
print('check 4 (de Sitter):',
      sp.simplify(sp.expand(ser) - (q/sv - sp.Rational(5, 6)*q*H**2*sv)) == 0)
