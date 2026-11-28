r"""
Kasner (-1/3, 2/3, 2/3): G = d_zhat Phi^R / (q v / T^2) with one-at-a-time variations of every
numerical parameter, and the Milne control (1, 0, 0), flat, where G = 0 exactly (C = 0 there, so the
whole first-order self-force must vanish).  Writes drag_convergence.json.
"""
import json, time
import numpy as np
from compute_G import run

if __name__ == "__main__":
    base = dict(du=0.25, nw_pan=20, kmin=1e-6, kc=100.0, Omega_start=150.0, N_ic=8, rtol=1e-12)
    variations = [("baseline", {}),
                  ("du=0.5", dict(du=0.5)), ("du=0.125", dict(du=0.125)),
                  ("nw=10", dict(nw_pan=10)), ("nw=40", dict(nw_pan=40)),
                  ("kmin=1e-5", dict(kmin=1e-5)), ("kmin=1e-7", dict(kmin=1e-7)),
                  ("kc=50", dict(kc=50.0)), ("kc=200", dict(kc=200.0)),
                  ("Omega_start=80,N_ic=12", dict(Omega_start=80.0, N_ic=12)),
                  ("Omega_start=300", dict(Omega_start=300.0)),
                  ("N_ic=12", dict(N_ic=12)), ("rtol=1e-13", dict(rtol=1e-13))]
    res = {}
    for name, var in variations:
        kw = dict(base); kw.update(var)
        r = run(-1.0 / 3.0, 2.0 / 3.0, grid="w4", **kw)
        res[name] = dict(G=r["G"], mid=r["mid"], IR=r["IR"], UV=r["UV"], params=kw, seconds=r["seconds"])
        json.dump(res, open("drag_convergence.json", "w"), indent=1)
    Gs = np.array([v["G"] for v in res.values()])
    Gb = res["baseline"]["G"]
    res["_summary"] = dict(G_baseline=Gb, max_abs_dev=float(np.max(np.abs(Gs - Gb))), n_runs=len(Gs))
    milne = []
    for (ny, ymax) in [(24, 16.0), (32, 20.0), (40, 24.0)]:
        r = run(1.0, 0.0, grid="split", nw_pan=20, ny_pan=ny, ymax=ymax)
        milne.append(dict(ny_pan=ny, ymax=ymax, G_quadrature=r["G"], endpoint_remainder=r["endpoint_remainder"],
                          G_total=r["G"] + r["endpoint_remainder"], mid=r["mid"], UV=r["UV"]))
        res["_milne"] = milne
        json.dump(res, open("drag_convergence.json", "w"), indent=1)
    print(json.dumps(res["_summary"], indent=1)); print(json.dumps(milne, indent=1))
