"""Quadrature grids in (ln a, ln b) and the switch-on differences delta C, delta G."""
import numpy as np
from numpy.polynomial.legendre import leggauss
from math import pi


def composite(breaks, widths, nodes=8):
    """Composite Gauss-Legendre rule on consecutive intervals [breaks[i], breaks[i+1]] with panels of
    (at most) the given widths. Returns nodes, weights and the panel index of each node."""
    x, w = leggauss(nodes)
    X = []; W = []; P = []; ip = 0
    for i in range(len(breaks) - 1):
        lo, hi = breaks[i], breaks[i + 1]
        npan = max(1, int(np.ceil((hi - lo) / widths[i] - 1e-9)))
        e = np.linspace(lo, hi, npan + 1)
        for j in range(npan):
            X.append(0.5 * (e[j + 1] - e[j]) * x + 0.5 * (e[j + 1] + e[j]))
            W.append(0.5 * (e[j + 1] - e[j]) * w)
            P.append(np.full(nodes, ip)); ip += 1
    return np.concatenate(X), np.concatenate(W), np.concatenate(P)


def tensor(la_rule, lb_rule, a_log=True):
    """Tensor rule for da b db. The b rule is in ln b; the a rule is in ln a (a_log) or in a."""
    (xa, wa, pa), (xb, wb, pb) = la_rule, lb_rule
    LA, LB = np.meshgrid(xa, xb, indexing="ij")
    WA, WB = np.meshgrid(wa, wb, indexing="ij")
    PA, PB = np.meshgrid(pa, pb, indexing="ij")
    a = np.exp(LA.ravel()) if a_log else LA.ravel().copy()
    b = np.exp(LB.ravel())
    # da b db = a b^2 dln a dln b  (or da b^2 dln b)
    W = (WA * WB).ravel() * b * b * (a if a_log else 1.0)
    return a, b, W, PA.ravel(), PB.ravel()


def differences(a, b, W, out, son, p1, p2, kmin=0.0):
    """delta C and delta G (q = v0 = 1) for each s_on; nodes with physical k < kmin are dropped."""
    al1 = 2 * (1 - p1); al2 = 2 * (1 - p2); beta = 1 - 2 * p1
    dC = np.zeros(len(son)); dG = np.zeros(len(son)); IC = np.zeros(len(son)); IG = np.zeros(len(son))
    for j, s in enumerate(son):
        u = out[:, j, 0]; v = out[:, j, 1]
        keep = np.ones(a.size, bool)
        if kmin > 0:
            k2 = a * a * np.exp(-al1 * s) + b * b * np.exp(-al2 * s)
            keep = k2 >= kmin * kmin
        IC[j] = np.sum((W * u)[keep])
        IG[j] = np.sum((W * (v - a * a * np.exp((1 - al1) * s) * u))[keep])
        dC[j] = np.exp(-s) / (2 * pi**2) * IC[j]
        dG[j] = -np.exp(-2 * s) / (2 * pi**2 * beta) * IG[j]
    return dC, dG, IC, IG
