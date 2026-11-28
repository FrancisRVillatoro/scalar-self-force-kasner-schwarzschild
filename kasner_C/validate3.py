r"""Validation of kasner3.C3 on points with known C (axisymmetric scan and isotropic closed form)."""
import sys, json
from kasner3 import C3
REF = {"iso": ((1/3, 1/3, 1/3), -0.152315527015),
       "schw": ((-1/3, 2/3, 2/3), -0.0010117976),
       "p05": ((0.5, 0.25, 0.25), -0.1411739243),
       "p08": ((0.8, 0.1, 0.1), -0.0700745075)}
if __name__ == "__main__":
    fname = sys.argv[1]
    jobs = [s.split(":") for s in sys.argv[2].split(",")]       # key:pole:nphi:nw:ny:du
    try:
        res = json.load(open(fname))
    except FileNotFoundError:
        res = {}
    for key, pole, nphi, nw, ny, du in jobs:
        tag = f"{key}_pole{pole}_nphi{nphi}_nw{nw}_ny{ny}_du{du}"
        if tag in res:
            continue
        p, Cref = REF[key]
        r = C3(p, pole=None if pole == "d" else int(pole), nphi_pan=int(nphi), nw_pan=int(nw), ny_pan=int(ny), du=float(du))
        r["ref"] = Cref; r["diff"] = r["C"] - Cref
        print(f"   {tag}: C - ref = {r['diff']:+.3e}", flush=True)
        res[tag] = r
        json.dump(res, open(fname, "w"), indent=1)
