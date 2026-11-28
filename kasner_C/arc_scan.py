r"""
C along the vacuum Kasner circle, one arc in the BKL parametrisation
    p = (-u, 1+u, u(1+u)) / (1+u+u^2),   u in [1, inf)
(u = 1: Schwarzschild (-1/3, 2/3, 2/3); u -> inf: Milne-type (0, 0, 1)).
Every vacuum Kasner triple is a permutation of exactly one point of this arc.
Resolutions:  Ra = (nw 4, ny 8, nphi 1, du 0.5),  Rb = (nw 6, ny 14, ymax 28, nphi 2, du 0.5),
Rc = (nw 6, ny 18, ymax 36, nphi 3, du 0.25): independent check near Milne.
RaIR = Ra with kappa_min = 1e-8 instead of 1e-6: infrared check (difference RaIR - Ra).
Usage: python3 arc_scan.py out.json u1,u2,... Ra|Rb|Rc|RaIR|both
"""
import sys, json
import numpy as np
from kasner3 import C3, bkl

RES = {"Ra": dict(nw_pan=4, ny_pan=8, nphi_pan=1, du=0.5),
       "Rb": dict(nw_pan=6, ny_pan=14, ymax=28.0, nphi_pan=2, du=0.5),
       "Rc": dict(nw_pan=6, ny_pan=18, ymax=36.0, nphi_pan=3, du=0.25),
       "RaIR": dict(nw_pan=4, ny_pan=8, nphi_pan=1, du=0.5, kmin=1e-8)}

if __name__ == "__main__":
    fname = sys.argv[1]
    us = [float(eval(v)) for v in sys.argv[2].split(",")]
    which = sys.argv[3] if len(sys.argv) > 3 else "both"
    keys = ["Ra", "Rb"] if which == "both" else [which]
    try:
        res = json.load(open(fname))
    except FileNotFoundError:
        res = {}
    for key in keys:
        for u in us:
            tag = f"u{u:.6f}_{key}"
            if tag in res:
                continue
            r = C3(bkl(u), **RES[key])
            r["u"] = u; r["res"] = key
            res[tag] = r
            json.dump(res, open(fname, "w"), indent=1)
