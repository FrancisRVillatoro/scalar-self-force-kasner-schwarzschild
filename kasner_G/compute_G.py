r"""
First-order (in the residual velocity v) gradient of the regular field of a scalar charge moving
along the stretched direction z of a Kasner spacetime (p1, p2, p2):

    G = d_zhat Phi^R / (q v / T^2)  at the particle (comoving frame),
    G = (1/(2 pi^2)) \int_0^1 dc [ I_mid(c) + I_IR(c) + I_UV(c) ],
    I_mid(c) = \int_{ln kmin}^{ln kc} kappa^3 D(kappa, c) du,   kappa = e^u,
    D = I - I_1 = (1/beta) [ B R^{(b)}(0) + A R^{(1)}(0) ],   A = k_z^2, B = k_perp^2,  beta = 1 - 2 p1,
    I_IR(c) = - I1(c) kmin,   I1(c) = 4 pi c^2 [4 p2 - 2 p1 - 1 - 4 (p2 - p1) c^2]   (kappa^2 I_1),
    I_UV(c) = sum_{n>=2} I_n(c) kc^{3-2n} / (2n-3),  I_n(c) = (1/beta)[(1-c^2) G^{(b)}_n + c^2 G^{(1)}_n]
              (adiabatic coefficients at kappa = 1).
R^{(lam)} = phi - phi_0 - phi_1 is the adiabatic remainder of the retarded mode for the source
4 pi e^{lam s} (drag_core.batch_mode with rem = 1).  The identity A phi^{(a)} + B phi^{(b)} = 4 pi
removes the source e^{a s}, whose backward integration is ill conditioned.

The c-grid is either c = w^4 on [0, 1] (Kasner) or split at cs with c = 1 - (1-cs) e^{-y} on [cs, 1)
(Milne, where the k_perp -> 0 modes are never adiabatic).
Usage: python3 compute_G.py p1 p2   (prints G and its parts for the base parameters)
"""
import sys, time
import numpy as np
from numpy.polynomial.legendre import leggauss
from math import pi
from drag_core import batch_mode, adiabatic_GH


def composite_gl(a, b, npan, nodes):
    x, w = leggauss(nodes)
    edges = np.linspace(a, b, npan + 1)
    X = []; Wt = []
    for i in range(npan):
        lo, hi = edges[i], edges[i + 1]
        X.append(0.5 * (hi - lo) * x + 0.5 * (hi + lo))
        Wt.append(0.5 * (hi - lo) * w)
    return np.concatenate(X), np.concatenate(Wt)


def I1_coef(c, p1, p2):
    """kappa^2 I_1 for v0 = 1."""
    return 4 * pi * c**2 * (4 * p2 - 2 * p1 - 1 - 4 * (p2 - p1) * c**2)


def In_coefs(c, p1, p2, N):
    """I_n(c), n = 0..N (I_0 = 0)."""
    a = 2 * (1 - p1); b = 2 * (1 - p2); beta = 1 - 2 * p1
    Gb, _ = adiabatic_GH(c * c, 1 - c * c, a, b, b, N)
    G1, _ = adiabatic_GH(c * c, 1 - c * c, a, b, 1.0, N)
    return ((1 - c * c) * Gb + c * c * G1) / beta


def uv_tail(c, p1, p2, kc, N=8):
    I = In_coefs(c, p1, p2, N)
    out = np.zeros_like(c)
    for n in range(2, N + 1):
        out += I[n] * kc**(3 - 2 * n) / (2 * n - 3)
    last = np.abs(I[N] * kc**(3 - 2 * N) / (2 * N - 3))
    return out, last


def integrand_c(cvals, p1, p2, du=0.25, kmin=1e-6, kc=100.0, unodes=8, Omega_start=150.0, N_ic=8,
                rtol=1e-12):
    """I_mid + I_IR + I_UV at each c (per unit v0), with the parts."""
    a = 2 * (1 - p1); b = 2 * (1 - p2); beta = 1 - 2 * p1
    umin, umax = np.log(kmin), np.log(kc)
    npan = int(round((umax - umin) / du))
    U, WU = composite_gl(umin, umax, npan, unodes)
    kap = np.exp(U)
    KK, CC = np.meshgrid(kap, cvals, indexing="ij")
    A = (KK * CC)**2; B = KK**2 * (1 - CC**2)
    Rb, _, st_b = batch_mode(A.ravel(), B.ravel(), p1, p2, b, 1, Omega_start, N_ic, rtol)
    R1, _, st_1 = batch_mode(A.ravel(), B.ravel(), p1, p2, 1.0, 1, Omega_start, N_ic, rtol)
    D = ((B.ravel() * Rb + A.ravel() * R1) / beta).reshape(KK.shape)
    Imid = np.sum((WU[:, None] * KK**3) * D, axis=0)
    IIR = -I1_coef(cvals, p1, p2) * kmin
    IUV, last = uv_tail(cvals, p1, p2, kc)
    return Imid + IIR + IUV, dict(mid=Imid, IR=IIR, UV=IUV, uv_last=last, D=D, U=U, WU=WU,
                                  maxsteps=int(max(st_b.max(), st_1.max())))


def c_grid_w4(nw_pan, wnodes=8, wmax=1.0):
    W, WW = composite_gl(0.0, wmax, nw_pan, wnodes)
    return W**4, 4 * W**3 * WW


def c_grid_split(nw_pan, ny_pan, cs=0.5, ymax=16.0, nodes=8):
    W, WW = composite_gl(0.0, 1.0, nw_pan, nodes)
    c1 = cs * W**4; w1 = cs * 4 * W**3 * WW
    Y, WY = composite_gl(0.0, ymax, ny_pan, nodes)
    c2 = 1 - (1 - cs) * np.exp(-Y); w2 = (1 - cs) * np.exp(-Y) * WY
    return np.concatenate([c1, c2]), np.concatenate([w1, w2]), Y


def run(p1, p2, grid="w4", du=0.25, nw_pan=20, ny_pan=24, cs=0.5, ymax=16.0, kmin=1e-6, kc=100.0,
        Omega_start=150.0, N_ic=8, rtol=1e-12, verbose=True):
    t0 = time.time()
    if grid == "w4":
        cval, wc = c_grid_w4(nw_pan); Y = None
    else:
        cval, wc, Y = c_grid_split(nw_pan, ny_pan, cs, ymax)
    Ic, parts = integrand_c(cval, p1, p2, du, kmin, kc, Omega_start=Omega_start, N_ic=N_ic, rtol=rtol)
    G = np.sum(wc * Ic) / (2 * pi**2)
    out = dict(G=G, mid=np.sum(wc * parts["mid"]) / (2 * pi**2), IR=np.sum(wc * parts["IR"]) / (2 * pi**2),
               UV=np.sum(wc * parts["UV"]) / (2 * pi**2), c=cval, wc=wc, Ic=Ic, parts=parts)
    rem = 0.0
    if grid == "split":
        # endpoint c -> 1: neglected piece from the local behaviour of I(c) on the last y-panel
        n2 = Y.size; yy = Y[-8:]; II = Ic[-8:]
        if np.all(II != 0) and np.all(np.sign(II) == np.sign(II[0])):
            g, lnK = np.polyfit(yy, np.log(np.abs(II)), 1)
            delta = (1 - cs) * np.exp(-ymax)
            rem = np.sign(II[0]) * np.exp(lnK + g * ymax) * delta / (1 - g) / (2 * pi**2) if g < 1 else np.nan
        else:
            rem = np.nan
        out["endpoint_remainder"] = rem
    out["seconds"] = time.time() - t0
    if verbose:
        print(f"p=({p1:.4f},{p2:.4f}) grid={grid} du={du} nw={nw_pan} ny={ny_pan} kmin={kmin:g} kc={kc:g} "
              f"Om={Omega_start} Nic={N_ic} rtol={rtol:g}: G = {G:+.10e} (mid {out['mid']:+.6e}, "
              f"IR {out['IR']:+.2e}, UV {out['UV']:+.6e}; endpoint {rem:+.1e}); max steps "
              f"{parts['maxsteps']}; {out['seconds']:.1f}s")
    return out


if __name__ == "__main__":
    p1 = float(eval(sys.argv[1])); p2 = float(eval(sys.argv[2]))
    grid = sys.argv[3] if len(sys.argv) > 3 else "w4"
    run(p1, p2, grid=grid)
