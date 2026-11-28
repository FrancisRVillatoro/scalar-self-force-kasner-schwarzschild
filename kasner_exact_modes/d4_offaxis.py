r"""
Off-axis test of the production Kasner modes against exact modes (Schwarzschild exponents).

For each (k, c) the exact adiabatic modes at T = 1 for the sources 4 pi e^{s} and 4 pi e^{2s/3} are built
from the Frobenius solutions of d4_exact.py (biconfluent Heun functions and a particular series), matched
to the adiabatic series at Omega = 400, and compared with
  * phi(0) from the production code for C (d3_lib.batch_phi: C port of fastmodes, Omega_start = 150,
    series to phi^[8], DOP853 at rtol 1e-12), and
  * the remainders R = phi - phi^[0] - phi^[1] at s = 0 from the production code for G
    (drag_core.batch_mode with rem = 1), for both sources.
A, B are the float64 values used by the production codes, converted exactly to mpmath.
Output: out/d4_offaxis.json and a printed summary.
"""
import os, sys, json, time
from fractions import Fraction
import numpy as np
import mpmath as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "kasner_convergence"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "kasner_G"))
import d4_exact as X
import d3_lib
import drag_core

P1, P2 = -1.0 / 3.0, 2.0 / 3.0
BETA = 1.0 - 2.0 * P1                      # 5/3
KS = [1e-3, 1e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
CS = [1e-3, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.999]


def main():
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    so = os.path.join(HERE, "d3_kernel.so")
    cc = d3_lib.build_lib(so)
    d3_lib.load_lib(so)
    kk, cc_ = np.meshgrid(np.array(KS), np.array(CS), indexing="ij")
    kk = kk.ravel(); cc_ = cc_.ravel()
    A = (kk * cc_)**2
    B = kk**2 * (1.0 - cc_**2)
    t0 = time.time()
    phiC, s0C, stC = d3_lib.batch_phi(A, B, P1, P2, Omega_start=150.0, N_ic=8, rtol=1e-12, trunc="all")
    R1, s01, st1 = drag_core.batch_mode(A, B, P1, P2, 1.0, 1)
    Rb, s0b, stb = drag_core.batch_mode(A, B, P1, P2, 2.0 * (1.0 - P2), 1)
    t_prod = time.time() - t0
    rows = []
    t0 = time.time()
    for i in range(kk.size):
        Am = mp.mpf(float(A[i])); Bm = mp.mpf(float(B[i]))
        e1 = X.exact_mode(Am, Bm, Fraction(1), Omega_match=400, J=24)
        eb = X.exact_mode(Am, Bm, Fraction(2, 3), Omega_match=400, J=24)
        with mp.workdps(e1["dps"]):
            # identity with the biconfluent Heun form at u = 1
            kz = mp.sqrt(Am); L = mp.sqrt(3 * kz / 4) * (1 + 1j)
            delta = -mp.mpf(9) * Bm / (2 * L)
            heun = mp.exp(-L**2 / 2) * X.heunB0(delta, L, mp.mpf(10) ** (-e1["dps"]))
            reg1 = X.homogeneous_and_particular(Am, Bm, Fraction(1), 0, e1["dps"])["reg"][0]
            heun_err = abs(heun - reg1) / abs(reg1)
        k = float(kk[i])
        row = dict(k=k, c=float(cc_[i]), A=float(A[i]), B=float(B[i]), s0=float(s0C[i]),
                   steps_C=int(stC[i]), steps_G1=int(st1[i]), steps_Gb=int(stb[i]),
                   phi_exact=float(e1["phi"]), phi_prod=float(phiC[i]),
                   phi_rel=float(abs((phiC[i] - e1["phi"]) / e1["phi"])),
                   k2phi_abs=float(abs(k**2 * (phiC[i] - e1["phi"]))),
                   R1_exact=float(e1["rem"]), R1_prod=float(R1[i]),
                   R1_rel=float(abs((R1[i] - e1["rem"]) / e1["rem"])),
                   Rb_exact=float(eb["rem"]), Rb_prod=float(Rb[i]),
                   Rb_rel=float(abs((Rb[i] - eb["rem"]) / eb["rem"])),
                   D_abs=float(abs(k**2 * ((B[i] * (Rb[i] - eb["rem"]) + A[i] * (R1[i] - e1["rem"])) / BETA))),
                   D_exact=float(k**2 * (B[i] * eb["rem"] + A[i] * e1["rem"]) / BETA),
                   dps=int(max(e1["dps"], eb["dps"])), wronskian_err=float(max(e1["wronskian_err"], eb["wronskian_err"])),
                   series_last=float(max(e1["series_last"], eb["series_last"])), heun_rel=float(heun_err))
        rows.append(row)
        print(f"k={k:8.3g} c={row['c']:6.3g}  phi rel {row['phi_rel']:.2e}  k2phi abs {row['k2phi_abs']:.2e}  "
              f"R1 rel {row['R1_rel']:.2e}  Rb rel {row['Rb_rel']:.2e}  k2D abs {row['D_abs']:.2e}  "
              f"steps {row['steps_C']}  dps {row['dps']}", flush=True)
    t_exact = time.time() - t0
    summ = dict(
        n_nodes=len(rows), compiler=cc, t_production_s=t_prod, t_exact_s=t_exact,
        max_phi_rel=max(r["phi_rel"] for r in rows), max_k2phi_abs=max(r["k2phi_abs"] for r in rows),
        max_R1_rel=max(r["R1_rel"] for r in rows), max_Rb_rel=max(r["Rb_rel"] for r in rows),
        max_k2D_abs=max(r["D_abs"] for r in rows),
        max_heun_rel=max(r["heun_rel"] for r in rows), max_wronskian_err=max(r["wronskian_err"] for r in rows),
        max_series_last=max(r["series_last"] for r in rows),
        dps_range=[min(r["dps"] for r in rows), max(r["dps"] for r in rows)])
    json.dump(dict(summary=summ, rows=rows), open(os.path.join(HERE, "out", "d4_offaxis.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
