r"""
Variant of compute_C with a split c-grid adapted to an integrable endpoint
singularity at c -> 1 (needed for the Milne test, where k_perp -> 0 modes
are never adiabatic):
    c in [0, cs]:  c = cs w^4,                       w in [0,1]
    c in [cs, 1):  c = 1 - (1 - cs) e^{-y},          y in [0, ymax]
plus an estimate of the neglected piece c in (1 - (1-cs)e^{-ymax}, 1)
from the local power law of I(c).
"""
import time
import numpy as np
from math import pi
from fastmodes import batch_phi
from compute_C import composite_gl, uv_tail

def I_of_c(cvals, p1, p2, du, kmin, kc, unodes=8, Omega_start=150.0, N_ic=8, rtol=1e-12):
    a = 2 * (1 - p1); b = 2 * (1 - p2)
    umin, umax = np.log(kmin), np.log(kc)
    U, WU = composite_gl(umin, umax, int(round((umax - umin) / du)), unodes)
    kap = np.exp(U)
    KK, CC = np.meshgrid(kap, cvals, indexing="ij")
    A = (KK * CC)**2; B = KK**2 * (1 - CC**2)
    phi, s0, steps = batch_phi(A.ravel(), B.ravel(), p1, p2, Omega_start, N_ic, rtol)
    D = phi.reshape(KK.shape) - 4 * pi / KK**2
    Imid = np.sum((WU[:, None] * KK**3) * D, axis=0)
    return Imid - 4 * pi * kmin + uv_tail(cvals, a, b, kc), steps.max()

def run_split(p1, p2, du=0.25, nw_pan=10, ny_pan=16, cs=0.5, ymax=16.0, kmin=1e-6, kc=100.0):
    t0 = time.time()
    W, WW = composite_gl(0.0, 1.0, nw_pan, 8)
    c1 = cs * W**4; w1 = cs * 4 * W**3 * WW
    Y, WY = composite_gl(0.0, ymax, ny_pan, 8)
    c2 = 1 - (1 - cs) * np.exp(-Y); w2 = (1 - cs) * np.exp(-Y) * WY
    I1, m1 = I_of_c(c1, p1, p2, du, kmin, kc)
    I2, m2 = I_of_c(c2, p1, p2, du, kmin, kc)
    C1 = np.sum(w1 * I1) / (2 * pi**2); C2 = np.sum(w2 * I2) / (2 * pi**2)
    # endpoint remainder: fit I ~ K (1-c)^{-g} on the last two y-panels
    yy = Y[-16:]; II = I2[-16:]
    good = np.isfinite(II) & (np.abs(II) > 0)
    if np.all(np.sign(II) == np.sign(II[0])):
        g, lnK = np.polyfit(yy, np.log(np.abs(II)), 1)  # ln|I| = g*y + lnK ; (1-c) ~ e^{-y}
        g = g  # I ~ e^{g y}
        delta = (1 - cs) * np.exp(-ymax)
        Iend = np.sign(II[0]) * np.exp(lnK + g * ymax)
        rem = Iend * delta / (1 - g) / (2 * pi**2) if g < 1 else np.nan
    else:
        rem = np.nan; g = np.nan
    C = C1 + C2
    print(f"p=({p1:.4f},{p2:.4f}) du={du} nw={nw_pan} ny={ny_pan} ymax={ymax} kmin={kmin:g} kc={kc:g}: "
          f"C = {C:+.10f}  [c<cs {C1:+.10f}, c>cs {C2:+.10f}], endpoint remainder ~ {rem:+.2e} "
          f"(I ~ (1-c)^-{g:.3f}), max steps {max(m1, m2)}, {time.time()-t0:.0f}s")
    return C, rem

if __name__ == "__main__":
    import sys
    p1 = float(eval(sys.argv[1])); p2 = float(eval(sys.argv[2]))
    for args in [(0.25, 10, 16, 0.5, 12.0), (0.25, 10, 24, 0.5, 16.0), (0.125, 20, 32, 0.5, 16.0)]:
        run_split(p1, p2, du=args[0], nw_pan=args[1], ny_pan=args[2], cs=args[3], ymax=args[4])
