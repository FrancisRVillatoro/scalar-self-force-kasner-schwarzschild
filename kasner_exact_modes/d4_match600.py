"""Reference check: exact modes of d4_offaxis.py matched to the adiabatic series at Omega = 400 and at
Omega = 600, compared in multiple precision (largest relative difference over the 72 points)."""
import json, os, sys
from fractions import Fraction
import mpmath as mp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import d4_exact as X
d = json.load(open(os.path.join(HERE, "out", "d4_offaxis.json")))
worst = dict(phi=mp.mpf(0), R1=mp.mpf(0), Rb=mp.mpf(0), phib=mp.mpf(0))
for r in d["rows"]:
    Am = mp.mpf(r["A"]); Bm = mp.mpf(r["B"])
    for lam, key, keyr in [(Fraction(1), "phi", "R1"), (Fraction(2, 3), "phib", "Rb")]:
        e4 = X.exact_mode(Am, Bm, lam, Omega_match=400, J=24)
        e6 = X.exact_mode(Am, Bm, lam, Omega_match=600, J=24)
        with mp.workdps(60):
            worst[key] = max(worst[key], abs(e6["phi"] / e4["phi"] - 1))
            worst[keyr] = max(worst[keyr], abs(e6["rem"] / e4["rem"] - 1))
out = {k: mp.nstr(v, 3) for k, v in worst.items()}
print(json.dumps(out))
json.dump(out, open(os.path.join(HERE, "out", "d4_match600.json"), "w"))
