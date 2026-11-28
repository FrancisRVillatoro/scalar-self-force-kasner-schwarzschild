r"""Per-mode comparison with Barack and Burko (2000), Fig. 3B (regularised modes f^l - A L - B at
r = 12, 6, 2.01 M, l = 1..17; symbols digitised from the published raster figure, bb_fig3b.json).
Our modes: Richardson-extrapolated (h = 0.0125, 0.00625) and smoothed along the worldline."""
import json, sys
import numpy as np
import plunge as P
from modes import Kin
from exterior_analysis import regularised_modes
bb = json.load(open("bb_fig3b.json"))
bb["2.01"]["2"] = -2.102                         # symbol touching the frame, read separately
f1, f2 = "ext_h0.00625_L25.npz", "ext_h0.0125_L25.npz"
tr = P.FallFromRest(float(np.load(f1)["r0"]))
r_eval = np.array([12.0, 6.0, 2.01])
eta_e = tr.eta_of_r(r_eval); kin = Kin(tr, eta_e)
reg1, _, h1 = regularised_modes(f1, tr, eta_e, kin, 25)
reg2, _, h2 = regularised_modes(f2, tr, eta_e, kin, 25)
reg = reg1 + (reg1 - reg2) / ((h2 / h1)**2 - 1)
fU = -reg[0]; fv = -reg[1]; fu = (kin.a - 4) / 4 * fU
ft, fr = fu + fv, fv - fu
rows = []
diffs = []
for k, (rr, kt, kr) in enumerate([(12.0, "12_t", "12_r"), (6.0, "6_t", "6_r"), (2.01, "2.01", "2.01")]):
    for l in range(1, 18):
        ot, orr = np.log10(abs(ft[l, k])), np.log10(abs(fr[l, k]))
        bt = bb[kt].get(str(l)); br = bb[kr].get(str(l))
        rows.append(dict(r=rr, l=l, ours_t=ot, ours_r=orr, bb_t=bt, bb_r=br))
        if bt is not None:
            diffs.append(ot - bt)
        if br is not None and kr != kt:
            diffs.append(orr - br)
diffs = np.array(diffs)
print(f"log10 differences ours - BB over {diffs.size} symbols: mean {diffs.mean():+.3f}, rms {np.sqrt((diffs**2).mean()):.3f}, max |d| {np.abs(diffs).max():.3f}")
for rr in (12.0, 6.0, 2.01):
    sel = [x for x in rows if x["r"] == rr and x["l"] in (1, 2, 4, 8, 12, 17)]
    print(rr, [(x["l"], round(x["ours_t"], 2), x["bb_t"], round(x["ours_r"], 2), x["bb_r"]) for x in sel])
json.dump(dict(rows=rows, mean=float(diffs.mean()), rms=float(np.sqrt((diffs**2).mean())), maxabs=float(np.abs(diffs).max())),
          open("bb_modes_compare.json", "w"), indent=1)
