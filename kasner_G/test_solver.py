r"""
Solver tests for drag_core:
 (1) lam = 1, direct mode: agreement with the production solver for C (fastmodes.batch_phi);
 (2) exact Lommel solutions on the axes for lam = 1 and lam = a (Kasner -1/3, 2/3);
 (3) adiabatic remainder R = phi - phi_0 - phi_1 integrated directly, against the direct mode;
 (4) closed form of k_z^2 psi_1 against the Taylor-series adiabatic machinery.
"""
import os, sys, numpy as np, mpmath as mp
from math import pi
from drag_core import batch_mode, adiabatic_GH, drag_coefficients, I1_closed
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kasner_C"))
from fastmodes import batch_phi
mp.mp.dps = 40
p1, p2 = -1/3, 2/3
a, b = 2*(1-p1), 2*(1-p2)

rng = np.random.default_rng(1)
kap = np.exp(rng.uniform(np.log(1e-5), np.log(80), 400)); c = rng.uniform(0, 1, 400)
A, B = (kap*c)**2, kap**2*(1-c**2)
new, _, _ = batch_mode(A, B, p1, p2, 1.0, 0)
old, _, _ = batch_phi(A, B, p1, p2, 150.0, 8, 1e-12)
print(f"(1) lam=1 direct vs solver for C: max rel diff {np.max(np.abs(new-old)/np.abs(old)):.2e}")

ks = np.array([1e-3, 1e-2, 0.1, 0.5, 1.0, 3.0, 10.0, 40.0])
ex = {}
ex[("perp0", 1.0)] = [float(9*mp.pi/4*(4/(3*mp.mpf(k)))**mp.mpf(0.75)*mp.lommels2(mp.mpf(-0.25), 0, 3*mp.mpf(k)/4)) for k in ks]
ex[("perp0", a)] = [float(4*mp.pi/mp.mpf(k)**2) for k in ks]
ex[("z0", 1.0)] = [float(4*mp.pi/(3*mp.mpf(k)**3)*mp.lommels2(2, 0, 3*mp.mpf(k))) for k in ks]
ex[("z0", a)] = [float(36*mp.pi/(3*mp.mpf(k))**8*mp.lommels2(7, 0, 3*mp.mpf(k))) for k in ks]
for (ax, lam), vals in ex.items():
    A_ = ks**2 if ax == "perp0" else 0*ks; B_ = 0*ks if ax == "perp0" else ks**2
    num, _, _ = batch_mode(A_, B_, p1, p2, lam, 0)
    rel = np.abs(num-np.array(vals))/np.abs(np.array(vals))
    note = "   <- backward integration of the source e^{a s} is ill conditioned when k_perp dominates; never used (identity, test 7)" if (ax == "z0" and lam == a) else ""
    print(f"(2) axis {ax:5s} lam={lam:.4f}: max rel err {rel.max():.2e}{note}")

for lam in (1.0, a):
    kk = np.array([0.3, 1.0, 3.0, 10.0, 30.0, 80.0]); cc = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 0.99])
    K, Cc = np.meshgrid(kk, cc, indexing="ij"); A_, B_ = (K*Cc)**2, K**2*(1-Cc**2)
    phi, _, _ = batch_mode(A_, B_, p1, p2, lam, 0, rtol=1e-13)
    R, _, _ = batch_mode(A_, B_, p1, p2, lam, 1, rtol=1e-13)
    G, H = adiabatic_GH(A_.ravel(), B_.ravel(), a, b, lam, 3)
    lhs = R + G[0] + G[1]
    rel = np.abs(lhs - phi)/np.abs(phi)
    remrel = np.abs(phi - G[0] - G[1] - R)/np.abs(R)
    print(f"(3) lam={lam:.4f}: |phi - (phi0+phi1+R)|/|phi| max {rel.max():.1e};  relative to R: "
          + " ".join(f"k={k:g}:{remrel.reshape(K.shape)[i].max():.1e}" for i, k in enumerate(kk)))

cs = np.linspace(0.05, 1, 6)
P = drag_coefficients(cs, p1, p2, 3)
print("(4) psi_0(0) coefficient (must vanish):", np.max(np.abs(P[0])))
print("    k_z^2 psi_1 closed form / series:", np.round(I1_closed(1.0, cs, p1, p2)/(cs**2*P[1]), 12))

# (5) lam = b = 2/3 (the source used through the identity A phi^(a) + B phi^(b) = 4 pi)
ks2 = np.array([1e-3, 1e-2, 0.1, 0.5, 1.0, 3.0, 10.0, 40.0])
exb = [float(9*mp.pi/4*(4/(3*mp.mpf(k)))**mp.mpf(0.5)*mp.lommels2(mp.mpf(-0.5), 0, 3*mp.mpf(k)/4)) for k in ks2]
num, _, _ = batch_mode(ks2**2, 0*ks2, p1, p2, b, 0)
print(f"(5) axis perp0 lam=b: max rel err {np.max(np.abs(num-np.array(exb))/np.abs(np.array(exb))):.2e}")
num, _, _ = batch_mode(0*ks2, ks2**2, p1, p2, b, 0)
print(f"    axis z0    lam=b: max rel err {np.max(np.abs(num-4*pi/ks2**2)/(4*pi/ks2**2)):.2e}  (exact 4 pi / B)")
kk = np.array([0.3, 1.0, 3.0, 10.0, 30.0, 80.0]); cc = np.array([0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.9999])
K, Cc = np.meshgrid(kk, cc, indexing="ij"); A_, B_ = (K*Cc)**2, K**2*(1-Cc**2)
phi, _, _ = batch_mode(A_, B_, p1, p2, b, 0, rtol=1e-13)
R, _, _ = batch_mode(A_, B_, p1, p2, b, 1, rtol=1e-13)
G, H = adiabatic_GH(A_.ravel(), B_.ravel(), a, b, b, 3)
print(f"    lam=b: |phi - (phi0+phi1+R)|/|phi| max {np.max(np.abs(R + G[0] + G[1] - phi)/np.abs(phi)):.1e}")
# (6) R from the ODE against the adiabatic series sum_{n>=2} at large kappa (series accurate there)
for lam in (1.0, b):
    kk = np.array([20.0, 40.0, 80.0, 140.0]); cc = np.array([0.05, 0.3, 0.6, 0.9, 0.999])
    K, Cc = np.meshgrid(kk, cc, indexing="ij"); A_, B_ = (K*Cc)**2, K**2*(1-Cc**2)
    R, s0, _ = batch_mode(A_, B_, p1, p2, lam, 1, rtol=1e-13)
    G, H = adiabatic_GH(A_.ravel(), B_.ravel(), a, b, lam, 10)
    from drag_core import truncated_sum
    Rs, _ = truncated_sum(G, H, 2)
    rel = (np.abs(R - Rs)/np.abs(Rs)).reshape(K.shape)
    print(f"(6) lam={lam:.4f}: R(ODE) vs adiabatic series, max rel diff per kappa: "
          + " ".join(f"{k:g}:{rel[i].max():.1e}" for i, k in enumerate(kk))
          + "   (at kappa = 20, 40 the difference is the truncation error of the asymptotic series)")

# (7) identity A phi^(a) + B phi^(b) = 4 pi, where the direct lam = a integration is well conditioned (k_z dominant)
kk = np.array([1.0, 3.0, 10.0, 30.0]); cc = np.array([0.5, 0.7, 0.9, 0.99])
K, Cc = np.meshgrid(kk, cc, indexing="ij"); A_, B_ = (K*Cc)**2, K**2*(1-Cc**2)
pa, _, _ = batch_mode(A_, B_, p1, p2, a, 0, rtol=1e-13)
pb, _, _ = batch_mode(A_, B_, p1, p2, b, 0, rtol=1e-13)
print(f"(7) |A phi^(a) + B phi^(b) - 4 pi| / 4 pi: max {np.max(np.abs(A_.ravel()*pa + B_.ravel()*pb - 4*pi))/(4*pi):.1e}")
