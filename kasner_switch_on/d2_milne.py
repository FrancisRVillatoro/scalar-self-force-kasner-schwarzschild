"""Milne control of the switch-on test (Sec. III E of the article), T_on = 10, 1e2 and 1e3.

For each T_on: the signed integrals I_C and I_G of the differences switched minus adiabatic and their gross
(absolute) integrals, as computed by d2_run.py, and the parts with k_perp below the grid (k_perp < e^{-14}).
Per unit ln k_perp the integrand decreases linearly in k_perp there, so each part is the integral over
e^{-14} < k_perp < e^{-12} divided by e^2 - 1.

Reads res_milD4b20.json and raw_milD4b20.npz (python3 d2_run.py mil milD4b20 4 20 1);
writes milne_summary.json, which d2_summary.py reads.
"""
import json
import numpy as np

r = json.load(open("res_milD4b20.json"))
z = np.load("raw_milD4b20.npz")
a, b, W, out, son = z["a"], z["b"], z["W"], z["out"], z["son"]
al1 = 0.0                                  # alpha_1 = 2 (1 - p1) = 0 for the Milne exponents (1, 0, 0)
bu, inv = np.unique(b, return_inverse=True)
k12 = np.searchsorted(bu, np.exp(-12.0)) - 1
summary = []
for j, s in enumerate(son[:3]):
    gC = W * out[:, j, 0]
    gG = W * (out[:, j, 1] - a * a * np.exp((1.0 - al1) * s) * out[:, j, 0])
    cumC = np.cumsum(np.bincount(inv, weights=gC))
    cumG = np.cumsum(np.bincount(inv, weights=gG))
    summary.append(dict(T_on=float(np.exp(s)), IC=r["res"]["0"]["IC"][j], tailC=float(cumC[k12] / (np.e**2 - 1)),
                        IG=r["res"]["0"]["IG"][j], tailG=float(cumG[k12] / (np.e**2 - 1)),
                        grossC=r["res"]["grossC"][j], grossG=r["res"]["grossG"][j]))
json.dump(summary, open("milne_summary.json", "w"), indent=1)
for m in summary:
    print(f"Milne T_on={m['T_on']:.0f}: I_C + tail = {m['IC'] + m['tailC']:+.2e} (gross {m['grossC']:.1f}), "
          f"I_G = {m['IG']:+.2e} (gross {m['grossG']:.3e})")
