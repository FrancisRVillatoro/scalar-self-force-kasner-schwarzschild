"""Collect the switch-on results used in the article into d2_summary.json."""
import json
import numpy as np
from math import pi

C_K = -1.011797494e-3            # C, Schwarzschild exponents (adiabatic)
G_K = 3.047006186e-4           # G
KAP = -(C_K + G_K)
beta = 5.0 / 3.0               # 1 - 2 p1
out = {}
for tag, lab in (("kasD4b20", "S1"), ("kasD2b20", "S2")):
    r = json.load(open(f"res_{tag}.json"))
    son = np.array(r["son"][:6]); T = np.exp(son)
    R0 = r["res"]["0"]
    dC = np.array(R0["dC"]); dG = np.array(R0["dG"]); IC = np.array(R0["IC"]); IG = np.array(R0["IG"])
    asy = r["res"]["asym"]
    # delta C ~ (A s + B) e^{-s},  delta G ~ (A' s + B') e^{-2s}
    A = asy["AC"] / (2 * pi**2); B = asy["BC"] / (2 * pi**2)
    Ap = -asy["AG"] / (2 * pi**2 * beta); Bp = -asy["BG"] / (2 * pi**2 * beta)
    dC_as = (A * son + B) * np.exp(-son); dG_as = (Ap * son + Bp) * np.exp(-2 * son)
    kmin = {}
    for k in ("1e-08", "1e-06"):
        Rk = r["res"][k]
        kmin[k] = dict(dC=float(np.max(np.abs(np.array(Rk["dC"]) / dC - 1))),
                       dG=float(np.max(np.abs(np.array(Rk["dG"]) - dG) / np.abs(dG))))
    out[lab] = dict(Delta=r["Delta"], beta_bump=r["beta"], gamma_bump=r["gamma"], T_on=T.tolist(),
                    dC=dC.tolist(), dC_rel=(dC / abs(C_K)).tolist(), dG=dG.tolist(), dG_rel=(dG / G_K).tolist(),
                    dkappa_rel=(-(dC + dG) / KAP).tolist(), A=A, B=B, Ap=Ap, Bp=Bp,
                    ratio_dC_asym=(dC / dC_as).tolist(), ratio_dG_asym=(dG / dG_as).tolist(),
                    zero_dG_asym=float(np.exp(-Bp / Ap)), grossC=r["res"]["grossC"], grossG=r["res"]["grossG"],
                    kmin=kmin, nodes=r["nodes"], seconds=r["seconds"], IC=IC.tolist(), IG=IG.tolist(),
                    asym=asy)
# grid refinement (base domain) and solver settings
f1 = json.load(open("res_kasD4b20_f1.json")); f2 = json.load(open("res_kasD4b20_f2.json"))
out["refine"] = dict(dIC=float(np.max(np.abs(np.array(f1["res"]["0"]["IC"]) - np.array(f2["res"]["0"]["IC"])))),
                     dIG=float(np.max(np.abs(np.array(f1["res"]["0"]["IG"]) - np.array(f2["res"]["0"]["IG"])))),
                     nodes=[f1["nodes"], f2["nodes"]])
out["milne"] = json.load(open("milne_summary.json"))
json.dump(out, open("d2_summary.json", "w"), indent=1)

for lab in ("S1", "S2"):
    o = out[lab]
    print(f"{lab}: Delta={o['Delta']} A={o['A']:+.6f} B={o['B']:+.6f} A'={o['Ap']:+.6f} B'={o['Bp']:+.6f}; "
          f"zero of asymptotic dG at T_on={o['zero_dG_asym']:.0f}; kmin effects {o['kmin']}")
    for j, T in enumerate(o["T_on"]):
        print(f"   T_on=1e{np.log10(T):.0f}: dC/|C|={o['dC_rel'][j]:+.4e} (x{o['ratio_dC_asym'][j]:.4f} asym)  "
              f"dG/G={o['dG_rel'][j]:+.4e} (x{o['ratio_dG_asym'][j]:.4f})  dkappa/kappa={o['dkappa_rel'][j]:+.4e}")
print("refine:", out["refine"])
for m in out["milne"]:
    print(f"Milne T_on={m['T_on']:.0f}: I_C+tail={m['IC']+m['tailC']:+.2e} (gross {m['grossC']:.1f}), "
          f"I_G={m['IG']:+.2e} (gross {m['grossG']:.3e})")
