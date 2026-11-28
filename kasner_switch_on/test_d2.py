"""Short checks of d2_core against independent integrations (scipy DOP853) and the production
adiabatic solver of the Kasner code."""
import sys, time
import numpy as np
from math import pi
from scipy.integrate import solve_ivp
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "kasner_C")); sys.path.insert(0, os.path.join(ROOT, "kasner_G"))
from d2_core import run_nodes, start_points, bump, bump_norm
from fastmodes import batch_phi
from drag_core import adiabatic_GH

p1, p2 = -1/3, 2/3
al1, al2 = 2*(1-p1), 2*(1-p2)
Delta = 2.0
son = np.log([10.0, 100.0, 1000.0])
nodes = np.array([(0.3, 0.5), (2.0, 0.1), (0.01, 3.0), (10.0, 10.0), (1e-4, 1e-2), (40.0, 1.0), (1.0, 40.0), (70.0, 1.0), (1.0, 50.0)])
a, b = nodes[:, 0], nodes[:, 1]
t0 = time.time()
out, steps, tst = run_nodes(a, b, p1, p2, Delta, son)
print(f"d2_core: {time.time()-t0:.2f}s (incl. compile); steps A/B:", steps.tolist())

NB = bump_norm(40.0, 0.05)

def ref(ai, bi, lam, tstart, y0, switched, tend):
    w = lambda t: ai**2*np.exp(al1*t) + bi**2*np.exp(al2*t)
    def f(t, y):
        # y[2] = sigma, rising from 0 at t = Delta/2 to 1 at -Delta/2
        if switched:
            dsig = -2.0*bump(2*t/Delta, 40.0, 0.05)/(Delta*NB)
            sig = y[2] if t > -Delta/2 else 1.0
        else:
            dsig = 0.0; sig = 1.0
        return [y[1], -w(t)*y[0] + 4*pi*np.exp(lam*t)*sig, dsig]
    r = solve_ivp(f, (tstart, tend), list(y0) + [0.0], method="DOP853", rtol=1e-13, atol=1e-30, dense_output=True)
    return r.sol

for i, (ai, bi) in enumerate(nodes):
    # adiabatic reference for lam = 1 and lam = alpha1 (direct; fine for these nodes) from w = 150
    t0i = start_points(np.array([ai*ai]), np.array([bi*bi]), al1, al2, 150.0, 0.5*Delta)[0]
    res = {}
    for lam in (1.0, al1):
        G, H = adiabatic_GH(np.array([ai*ai*np.exp(al1*t0i)]), np.array([bi*bi*np.exp(al2*t0i)]), al1, al2, lam, 10)
        g = G.sum(0)[0]*np.exp(lam*t0i); hd = H.sum(0)[0]*np.exp(lam*t0i)
        sad = ref(ai, bi, lam, t0i, [g, hd], False, -son[-1])
        son_ = ref(ai, bi, lam, 0.5*Delta, [0.0, 0.0], True, -son[-1])
        res[lam] = (sad, son_)
    for j, sj in enumerate(son):
        du = res[1.0][1](-sj)[0] - res[1.0][0](-sj)[0]
        dv = ai**2*(res[al1][1](-sj)[0] - res[al1][0](-sj)[0])
        # physical production solver for the adiabatic mode
        A = ai**2*np.exp(-al1*sj); B = bi**2*np.exp(-al2*sj)
        phys = batch_phi(np.array([A]), np.array([B]), p1, p2)[0][0]
        scal = res[1.0][0](-sj)[0]*np.exp(sj)
        print(f"a={ai:8.2g} b={bi:8.2g} T_on={np.exp(sj):6.0f}: u={out[i,j,0]:+.12e} ref {du:+.12e} "
              f"(rel {abs(out[i,j,0]-du)/max(abs(du),1e-300):.1e}); v={out[i,j,1]:+.10e} ref {dv:+.10e}; "
              f"psi_ad e^s/phys-1 = {scal/phys-1:+.1e}")
