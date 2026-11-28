r"""
C = Phi^R(T=1) / q for a comoving scalar charge in Kasner (p1, p2, p2).

    C = (1/(2 pi^2)) \int_0^1 dc [ I_IR(c) + I_mid(c) + I_UV(c) ],
    I_mid(c) = \int_{ln kmin}^{ln kc} kappa^3 Dphi(kappa, c) du,  kappa = e^u,
    Dphi = phi_k(T=1) - 4 pi / kappa^2,   k_z = kappa c, k_perp = kappa sqrt(1-c^2),
    I_IR(c) ~ -4 pi kmin (subtraction term dominates for kappa -> 0),
    I_UV(c) = sum_n F_n(c) kc^{1-2n} / (2n-1) (adiabatic series, optimal truncation).

The c-integral uses c = w^4 (dc = 4 w^3 dw) and composite Gauss-Legendre in w;
the u-integral uses composite Gauss-Legendre panels of fixed width.
Usage: python3 compute_C.py p1 p2 du nw_panels kmin kc tag
"""
import sys, time, json
import numpy as np
from numpy.polynomial.legendre import leggauss
from math import pi
from fastmodes import batch_phi
from kasner_core import adiabatic_GH

def composite_gl(a, b, npan, nodes):
    x, w = leggauss(nodes)
    edges = np.linspace(a, b, npan + 1)
    X = []; Wt = []
    for i in range(npan):
        lo, hi = edges[i], edges[i + 1]
        X.append(0.5 * (hi - lo) * x + 0.5 * (hi + lo))
        Wt.append(0.5 * (hi - lo) * w)
    return np.concatenate(X), np.concatenate(Wt)

def uv_tail(c, a, b, kc, N=8):
    G, H = adiabatic_GH(c * c, 1 - c * c, a, b, N)
    F = G[1:]
    out = np.zeros_like(c)
    for i in range(c.size):
        tot = 0.0; last = np.inf
        for n in range(1, N + 1):
            term = F[n - 1, i] * kc**(1 - 2 * n) / (2 * n - 1)
            if abs(term) > last:
                break
            tot += term; last = abs(term)
        out[i] = tot
    return out

def run(p1, p2, du=0.25, nw_pan=20, kmin=1e-6, kc=100.0, unodes=8, wnodes=8,
        Omega_start=150.0, N_ic=8, rtol=1e-12, wmax=1.0, verbose=True):
    a = 2 * (1 - p1); b = 2 * (1 - p2)
    umin, umax = np.log(kmin), np.log(kc)
    npan_u = int(round((umax - umin) / du))
    U, WU = composite_gl(umin, umax, npan_u, unodes)
    Wn, WW = composite_gl(0.0, wmax, nw_pan, wnodes)
    Cn = Wn**4
    WC = 4 * Wn**3 * WW            # dc = 4 w^3 dw
    kap = np.exp(U)
    KK, CC = np.meshgrid(kap, Cn, indexing="ij")
    A = (KK * CC)**2; B = KK**2 * (1 - CC**2)
    t0 = time.time()
    phi, s0, steps = batch_phi(A.ravel(), B.ravel(), p1, p2, Omega_start, N_ic, rtol)
    t1 = time.time()
    phi = phi.reshape(KK.shape)
    D = phi - 4 * pi / KK**2
    Imid = np.sum((WU[:, None] * KK**3) * D, axis=0)       # per c node
    IIR = -4 * pi * kmin * np.ones_like(Cn)
    IUV = uv_tail(Cn, a, b, kc)
    Ic = Imid + IIR + IUV
    C = np.sum(WC * Ic) / (2 * pi**2)
    parts = dict(mid=np.sum(WC * Imid) / (2 * pi**2), IR=np.sum(WC * IIR) / (2 * pi**2),
                 UV=np.sum(WC * IUV) / (2 * pi**2))
    if verbose:
        print(f"p=({p1:.4f},{p2:.4f}) du={du} nw_pan={nw_pan} kmin={kmin:g} kc={kc:g} "
              f"Om={Omega_start} Nic={N_ic} rtol={rtol:g}: {KK.size} modes in {t1-t0:.1f}s, "
              f"max steps {steps.max()}")
        print(f"   C = {C:+.10f}   (mid {parts['mid']:+.10f}, IR {parts['IR']:+.3e}, UV {parts['UV']:+.10f})")
    return C, parts, dict(U=U, WU=WU, c=Cn, WC=WC, Ic=Ic, Imid=Imid, IUV=IUV, D=D)

if __name__ == "__main__":
    p1 = float(eval(sys.argv[1])); p2 = float(eval(sys.argv[2]))
    du = float(sys.argv[3]); nw = int(sys.argv[4]); kmin = float(sys.argv[5]); kc = float(sys.argv[6])
    tag = sys.argv[7] if len(sys.argv) > 7 else "run"
    C, parts, data = run(p1, p2, du, nw, kmin, kc)
    np.savez(f"C_{tag}.npz", C=C, **{k: v for k, v in data.items()})
    with open(f"C_{tag}.json", "w") as f:
        json.dump(dict(p1=p1, p2=p2, du=du, nw=nw, kmin=kmin, kc=kc, C=C, parts=parts), f, indent=1)
