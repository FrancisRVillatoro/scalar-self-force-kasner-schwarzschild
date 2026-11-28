r"""
Infrared check of the scan: R2 resolution with kappa_min = 1e-8 instead of 1e-6
at a few exponents.  The truncation error of the IR tail scales as
kappa_min^{3 - 2/beta_max}, beta_max = max(2(1-p1), 1+p1) >= 4/3, so it is largest
at the isotropic point (kappa_min^{3/2}).
Usage: python3 family_ir.py out.json p1_1,p1_2,...
"""
import sys, json
from family_scan import run_split, RES

if __name__ == "__main__":
    fname = sys.argv[1]
    p1s = [float(eval(v)) for v in sys.argv[2].split(",")]
    try:
        out = json.load(open(fname))
    except FileNotFoundError:
        out = {}
    for p1 in p1s:
        tag = f"{p1:.6f}_R2_kmin1e-8"
        if tag in out:
            continue
        r = run_split(p1, kmin=1e-8, **RES["R2"])
        r.pop("c"); r.pop("Ic")
        out[tag] = r
        print(f"p1={p1:+.4f} R2 kmin=1e-8: C={r['C']:+.12f}  {r['seconds']:.0f}s", flush=True)
        json.dump(out, open(fname, "w"), indent=1)
