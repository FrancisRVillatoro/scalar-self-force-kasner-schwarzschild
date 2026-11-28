r"""
C on the ray from the isotropic point through the vacuum point p_vac(u):
    p = c + s (p_vac(u) - c),  c = (1/3,1/3,1/3),  sum p_i = 1,  sum p_i^2 - 1 = (2/3)(s^2 - 1).
s > 1 (formal region, outside the circle): used to locate the zero curve of C next to the circle.
s < 1 (inside the circle: Bianchi I with a massless scalar field): spot checks of the sign of C.
u may be an expression, e.g. 1+3**0.5 (psi = 30 deg).
Usage: python3 arc_offcircle.py out.json u:s,u:s,... [Ra|Rb]
"""
import sys, json
import numpy as np
from kasner3 import C3, bkl
from arc_scan import RES

if __name__ == "__main__":
    fname = sys.argv[1]
    pts = [tuple(float(eval(x)) for x in t.split(":")) for t in sys.argv[2].split(",")]
    key = sys.argv[3] if len(sys.argv) > 3 else "Ra"
    try:
        res = json.load(open(fname))
    except FileNotFoundError:
        res = {}
    c = np.full(3, 1 / 3)
    for (u, s) in pts:
        tag = f"u{u:.6f}_s{s:.6f}_{key}"
        if tag in res:
            continue
        p = c + s * (bkl(u) - c)
        p = p / p.sum()
        r = C3(p, **RES[key])
        r.update(u=u, s=s, res=key)
        res[tag] = r
        json.dump(res, open(fname, "w"), indent=1)
