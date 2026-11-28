r"""
C(p1) along the axisymmetric Kasner-like family (p1, p2, p2), p1 + 2 p2 = 1.
Vacuum only at p1 = -1/3 (Schwarzschild interior) and p1 = 1 (Milne, C = 0);
for -1/3 < p1 < 1 the metric is a Bianchi I solution with a massless scalar
field (stiff fluid), sum p_i^2 = 1 - 6 p2 + 6 p2^2 ... <= 1.  p1 < -1/3 needs
sum p_i^2 > 1 (negative energy) and is only a formal continuation.

Split c-mesh (compute_C2): c = cs w^4 on [0, cs] (clusters nodes at c = 0, where
I(c) has a log singularity at p1 = -1/3 and a power singularity c^{(1+3p1)/(1-3p1)}
for p1 < -1/3), and c = 1 - (1-cs) e^{-y} on [cs, 1) (clusters at c = 1, where
I(c) ~ (1-c)^{-(3p1-2)/(3p1-1)} for p1 > 2/3), plus the endpoint remainder from a
local power-law fit.  Two resolutions per p1; the finer one is the reported
value and the difference is the error estimate.

Usage: python3 family_scan.py out.json p1_1,p1_2,...  [res]   res = R1 | R2 | both
"""
import sys, json, time
import numpy as np
from math import pi
from compute_C import composite_gl
from compute_C2 import I_of_c

RES = {"R1": dict(du=0.25, nw_pan=10, ny_pan=16, ymax=16.0),
       "R2": dict(du=0.125, nw_pan=20, ny_pan=24, ymax=20.0)}

def run_split(p1, du, nw_pan, ny_pan, ymax, cs=0.5, kmin=1e-6, kc=100.0, nfit=16):
    p2 = 0.5 * (1.0 - p1)
    t0 = time.time()
    W, WW = composite_gl(0.0, 1.0, nw_pan, 8)
    c1 = cs * W**4; w1 = cs * 4 * W**3 * WW
    Y, WY = composite_gl(0.0, ymax, ny_pan, 8)
    c2 = 1 - (1 - cs) * np.exp(-Y); w2 = (1 - cs) * np.exp(-Y) * WY
    I1, m1 = I_of_c(c1, p1, p2, du, kmin, kc)
    I2, m2 = I_of_c(c2, p1, p2, du, kmin, kc)
    C1 = float(np.sum(w1 * I1) / (2 * pi**2)); C2 = float(np.sum(w2 * I2) / (2 * pi**2))
    # endpoint remainder: I ~ K (1-c)^{-g} on the last nfit y-nodes
    yy, II = Y[-nfit:], I2[-nfit:]
    delta = (1 - cs) * np.exp(-ymax)
    if np.all(np.sign(II) == np.sign(II[0])) and np.all(II != 0):
        g, lnK = np.polyfit(yy, np.log(np.abs(II)), 1)
        Iend = np.sign(II[0]) * np.exp(lnK + g * ymax)
        rem = float(Iend * delta / (1 - g) / (2 * pi**2)) if g < 1 else float("nan")
    else:
        g, rem = float("nan"), float(II[-1] * delta / (2 * pi**2))
    out = dict(p1=p1, p2=p2, C=C1 + C2 + rem, C_lo=C1, C_hi=C2, remainder=rem, g_end=float(g),
               I_c0=float(I1[0]), I_c1=float(I2[-1]), c_first=float(c1[0]), c_last=float(c2[-1]),
               max_steps=int(max(m1, m2)), seconds=time.time() - t0,
               c=np.concatenate([c1, c2]).tolist(), Ic=np.concatenate([I1, I2]).tolist())
    return out

if __name__ == "__main__":
    fname = sys.argv[1]
    p1s = [float(eval(v)) for v in sys.argv[2].split(",")]
    which = sys.argv[3] if len(sys.argv) > 3 else "both"
    keys = ["R1", "R2"] if which == "both" else [which]
    try:
        results = json.load(open(fname))
    except FileNotFoundError:
        results = {}
    for p1 in p1s:
        for key in keys:
            tag = f"{p1:.6f}_{key}"
            if tag in results:
                continue
            r = run_split(p1, **RES[key])
            r["res"] = key
            results[tag] = r
            print(f"p1={p1:+.4f} {key}: C={r['C']:+.12f}  [lo {r['C_lo']:+.6e}, hi {r['C_hi']:+.6e}, rem {r['remainder']:+.2e}, g={r['g_end']:.3f}]"
                  f"  I(c0)={r['I_c0']:+.4e} I(c1)={r['I_c1']:+.4e}  steps {r['max_steps']}  {r['seconds']:.0f}s", flush=True)
            with open(fname, "w") as fh:
                json.dump(results, fh)
