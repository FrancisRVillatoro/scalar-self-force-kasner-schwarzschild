r"""
C for the Kasner exponents of the Schwarzschild interior,
(p1, p2) = (-1/3, 2/3), with one-at-a-time variations of every numerical
parameter, plus the Milne control case (p1, p2) = (1, 0), for which C = 0
(Milne is flat and a comoving charge in flat space has Phi^R = 0).
Writes kasner_convergence.json.
"""
import json, time
import numpy as np
from compute_C import run
from compute_C2 import run_split

if __name__ == "__main__":
    base = dict(du=0.25, nw_pan=20, kmin=1e-6, kc=100.0, Omega_start=150.0, N_ic=8, rtol=1e-12)
    variations = [("baseline", {}),
                  ("du=0.5", dict(du=0.5)), ("du=0.125", dict(du=0.125)),
                  ("nw=10", dict(nw_pan=10)), ("nw=40", dict(nw_pan=40)),
                  ("kmin=1e-5", dict(kmin=1e-5)), ("kmin=1e-7", dict(kmin=1e-7)),
                  ("kc=50", dict(kc=50.0)), ("kc=200", dict(kc=200.0)),
                  ("Omega_start=80", dict(Omega_start=80.0)), ("Omega_start=300", dict(Omega_start=300.0)),
                  ("N_ic=6", dict(N_ic=6)), ("rtol=1e-13", dict(rtol=1e-13))]
    results = {}
    for name, var in variations:
        kw = dict(base); kw.update(var)
        t0 = time.time()
        C, parts, _ = run(-1.0 / 3.0, 2.0 / 3.0, **kw)
        results[name] = dict(C=C, parts=parts, params=kw, seconds=time.time() - t0)
        with open("kasner_convergence.json", "w") as fh:
            json.dump(results, fh, indent=1)
    Cs = np.array([v["C"] for v in results.values()])
    Cb = results["baseline"]["C"]
    summary = dict(C_baseline=Cb, max_abs_dev=float(np.max(np.abs(Cs - Cb))), n_runs=len(Cs))
    # Milne control (flat space): C must vanish
    milne = []
    for (du, nw, ny, cs, ymax) in [(0.25, 10, 16, 0.5, 12.0), (0.25, 10, 24, 0.5, 16.0)]:
        Cm, rem = run_split(1.0, 0.0, du=du, nw_pan=nw, ny_pan=ny, cs=cs, ymax=ymax)
        milne.append(dict(ymax=ymax, C_quadrature=Cm, endpoint_remainder=rem, C_total=Cm + rem))
    results["_summary"] = summary
    results["_milne"] = milne
    with open("kasner_convergence.json", "w") as fh:
        json.dump(results, fh, indent=1)
    print(json.dumps(summary, indent=1))
    print(json.dumps(milne, indent=1))
