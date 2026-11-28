r"""
Baseline runs saved for the figures and the final numbers:
  Kasner (-1/3, 2/3, 2/3): G, the c-integrand I(c) and its cumulative integral, and
  kappa = -(G + C), with C = Phi^R tau_s / q of Eq. (31) of the article, C = (-1.011797494 +- 0.000000001)e-3
  (joint refinement, kasner_convergence/d3_run.py);
  Milne (1, 0, 0): the same quantities (G must vanish).
Writes drag_baseline.json and drag_baseline.npz.
"""
import json
import numpy as np
from compute_G import run

C_KASNER = -1.011797494e-3     # Eq. (31) of the article (kasner_convergence/d3_run.py)
C_KASNER_ERR = 1e-12

if __name__ == "__main__":
    k = run(-1.0 / 3.0, 2.0 / 3.0, grid="w4")
    m = run(1.0, 0.0, grid="split", ny_pan=32, ymax=20.0)
    kappa = -(k["G"] + C_KASNER)
    out = dict(G_kasner=k["G"], C_kasner=C_KASNER, C_kasner_err=C_KASNER_ERR, kappa_kasner=kappa,
               parts_kasner=dict(mid=k["mid"], IR=k["IR"], UV=k["UV"]),
               G_milne_quadrature=m["G"], G_milne_endpoint=m["endpoint_remainder"],
               G_milne_total=m["G"] + m["endpoint_remainder"], parts_milne=dict(mid=m["mid"], IR=m["IR"], UV=m["UV"]))
    json.dump(out, open("drag_baseline.json", "w"), indent=1)
    np.savez("drag_baseline.npz", c_k=k["c"], w_k=k["wc"], I_k=k["Ic"], c_m=m["c"], w_m=m["wc"], I_m=m["Ic"])
    print(json.dumps(out, indent=1))
