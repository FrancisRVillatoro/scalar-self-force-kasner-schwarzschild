"""
Validation of the Kasner mode solver against exact Lommel-function solutions
on the two axes (k_z = 0 and k_perp = 0) of the (-1/3, 2/3, 2/3) Kasner case.

k_z = 0:     phi(T=1) = (4 pi / (3 k^3)) S_{2,0}(3 k)
k_perp = 0:  phi(T=1) = (9 pi / 4) (4 / (3 k))^{3/4} S_{-1/4,0}(3 k / 4)
where S_{mu,nu} is the Lommel function with non-oscillatory asymptotics,
i.e. the retarded response to a source present for all past times.
"""
import time
import numpy as np
import mpmath as mp
from kasner_core import KasnerModes, adiabatic_GH

mp.mp.dps = 40
km = KasnerModes(-1/3, 2/3, Omega_start=40.0, N_ic=6, rtol=1e-12)

print("series sanity: G0 =", adiabatic_GH(2.0, 3.0, km.a, km.b, 3)[0][0], " expected", 4*np.pi/5)

print("\nAxis k_z = 0 (A = 0, B = k^2):")
for k in [1e-3, 1e-2, 0.1, 0.5, 1.0, 3.0, 10.0]:
    t0 = time.time()
    num, info = km.phi0(0.0, k*k, return_info=True)
    dt = time.time() - t0
    ex = float(4*mp.pi/(3*mp.mpf(k)**3) * mp.lommels2(2, 0, 3*mp.mpf(k)))
    print(f"  k={k:8.3g}  num={num:+.15e}  exact={ex:+.15e}  rel={abs(num-ex)/abs(ex):.2e}  s0={info['s0']:.2f} nfev={info['nfev']} t={dt*1e3:.1f}ms")

print("\nAxis k_perp = 0 (A = k^2, B = 0):")
for k in [1e-3, 1e-2, 0.1, 0.5, 1.0, 3.0, 10.0]:
    t0 = time.time()
    num, info = km.phi0(k*k, 0.0, return_info=True)
    dt = time.time() - t0
    kk = mp.mpf(k)
    ex = float(9*mp.pi/4 * (4/(3*kk))**mp.mpf(0.75) * mp.lommels2(mp.mpf(-0.25), 0, 3*kk/4))
    print(f"  k={k:8.3g}  num={num:+.15e}  exact={ex:+.15e}  rel={abs(num-ex)/abs(ex):.2e}  s0={info['s0']:.2f} nfev={info['nfev']} t={dt*1e3:.1f}ms")

# ---- the production solver (numba DOP853, fastmodes.batch_phi) against the same exact values
from fastmodes import batch_phi
print("\nProduction solver fastmodes.batch_phi (Omega_start=150, N_ic=8, rtol=1e-12):")
ks = np.array([1e-3, 1e-2, 0.1, 0.5, 1.0, 3.0, 10.0])
for lab, A, B, exact in [
        ("k_z = 0   ", 0.0 * ks, ks**2,
         [float(4*mp.pi/(3*mp.mpf(k)**3) * mp.lommels2(2, 0, 3*mp.mpf(k))) for k in ks]),
        ("k_perp = 0", ks**2, 0.0 * ks,
         [float(9*mp.pi/4 * (4/(3*mp.mpf(k)))**mp.mpf(0.75) * mp.lommels2(mp.mpf(-0.25), 0, 3*mp.mpf(k)/4)) for k in ks])]:
    out, s0, steps = batch_phi(A, B, -1/3, 2/3, 150.0, 8, 1e-12)
    rel = np.abs(out - np.array(exact)) / np.abs(np.array(exact))
    print(f"  {lab}: max rel. error {rel.max():.2e}  (per k: " + " ".join(f"{x:.1e}" for x in rel) + ")")
