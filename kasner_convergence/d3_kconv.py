"""One-at-a-time variations of the numerical parameters of C for the Schwarzschild exponents
(Table of the Kasner convergence), with the C kernels and the initial data summed over all terms.
The quadrature is that of compute_C.run: uniform Gauss-Legendre panels in ln k from k_min to k_c and in
w = c^{1/4} from 0 to 1, eight nodes each, infrared tail -4 pi k_min and ultraviolet tail from the series."""
import os, sys, json, time
from math import pi, log
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d3_lib as L

P1, P2 = -1.0 / 3.0, 2.0 / 3.0
A1, A2 = 2 * (1 - P1), 2 * (1 - P2)


def composite(a, b, npan, nodes=8):
    return L.gl_panels(np.linspace(a, b, npan + 1), nodes)[:2]


def run_C(du=0.25, nw=20, kmin=1e-6, kc=100.0, Om=150.0, Nic=8, rtol=1e-12, trunc="all"):
    U, WU = composite(log(kmin), log(kc), int(round((log(kc) - log(kmin)) / du)))
    Wn, WW = composite(0.0, 1.0, nw)
    c = Wn**4; WC = 4 * Wn**3 * WW; k = np.exp(U)
    KK, CC = np.meshgrid(k, c, indexing="xy")
    phi, s0, st = L.batch_phi(((KK * CC)**2).ravel(), (KK**2 * (1 - CC**2)).ravel(), P1, P2,
                              Omega_start=Om, N_ic=Nic, rtol=rtol, trunc=trunc)
    D = phi.reshape(KK.shape) - 4 * pi / KK**2
    Ic = np.sum((WU * k**3)[None, :] * D, axis=1) - 4 * pi * kmin + L.uv_tail(c, A1, A2, kc)
    return float(np.sum(WC * Ic) / (2 * pi**2))


if __name__ == "__main__":
    lib = os.path.join(HERE, "build", "libd3.so")
    if not os.path.exists(lib):
        L.build_lib(lib)
    L.load_lib(lib)
    variants = [("Base", {}), ("Width 0.5", dict(du=0.5)), ("Width 0.125", dict(du=0.125)),
                ("10 panels", dict(nw=10)), ("40 panels", dict(nw=40)), ("kmin 1e-5", dict(kmin=1e-5)),
                ("kmin 1e-7", dict(kmin=1e-7)), ("kc 50", dict(kc=50.0)), ("kc 200", dict(kc=200.0)),
                ("Start 80", dict(Om=80.0)), ("Start 300", dict(Om=300.0)), ("6 terms", dict(Nic=6)),
                ("Tolerance 1e-13", dict(rtol=1e-13)),
                ("Base, smallest-term truncation", dict(trunc="optimal"))]
    res = {}
    for name, kw in variants:
        t0 = time.time()
        res[name] = run_C(**kw)
        print(f"{name:32s} 1e3 C = {res[name] * 1e3:+.13f}  ({time.time() - t0:.1f} s)", flush=True)
    json.dump(res, open(os.path.join(HERE, "out", "d3_kconv.json"), "w"), indent=1)
