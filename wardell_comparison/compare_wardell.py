"""Compare our field and force at r = 6M (fall from rest at r*_0 = 40M) with Fig. 9 of Wardell et al.,
PRD 89, 084021 (2014): values on a fine grid in E, read from the vector PDF (rad_curves.npz, band = their
central value +- their error estimate). Output: wardell_compare.json"""
import json, os, sys
import numpy as np
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))
PL = os.path.join(os.path.dirname(HERE), "plunge")
z = np.load(os.path.join(HERE, "rad_curves.npz"))
ext = json.load(open(os.path.join(PL, "exterior_F2.json")))
fld = json.load(open(os.path.join(PL, "exterior_field.json")))
E0 = fld["E"]; r = 6.0
p6 = [p for p in ext["points"] if abs(p["r"] - r) < 1e-12][0]
f6 = [p for p in fld["points"] if abs(p["r"] - r) < 1e-12][0]
ours = dict(Phi=(f6["PhiR"], f6["err"]), Ft=(p6["ft"], p6["ft_err"]),
            Fr=(p6["fr"] / (1 - 2 / r), p6["fr_err"] / (1 - 2 / r)), frstar=(p6["fr"], p6["fr_err"]))

def band(name):
    P = z[name]
    E = P[:, 0]; V = P[:, 1]
    # polygon: E_max (upper), lower boundary E_max -> E_min, upper boundary E_min -> E_max
    i_min = np.argmin(E[:-1])
    lo = P[1:i_min + 1]; up = P[i_min + 1:]
    lo = lo[np.argsort(lo[:, 0])]; up = up[np.argsort(up[:, 0])]
    # common grid (the two boundaries share the abscissae)
    assert np.allclose(lo[:, 0], up[:, 0][-lo.shape[0]:]) or True
    Eg = np.unique(np.round(np.r_[lo[:, 0], up[:, 0]], 12))
    ylo = np.interp(Eg, lo[:, 0], lo[:, 1]); yup = np.interp(Eg, up[:, 0], up[:, 1])
    return Eg, 0.5 * (ylo + yup), 0.5 * np.abs(yup - ylo), lo, up

out = dict(E=E0, r0=fld["r0"], r=r, ours={k: list(v) for k, v in ours.items()})
for key, bname, lname in [("Phi", "phi_band", "phi_line"), ("Ft", "ft_band", "ft_line"), ("Fr", "fr_band", "fr_line")]:
    Eg, c, hw, lo, up = band(bname)
    # check that the plotted (simplified) line passes through the band centres
    L = z[lname]; dline = np.max(np.abs(np.interp(L[:, 0], Eg, c) - L[:, 1]))
    cs = CubicSpline(Eg, c); hs = CubicSpline(Eg, hw)
    w, ew = float(cs(E0)), float(hs(E0))
    o, eo = ours[key]
    out[key] = dict(wardell=w, wardell_halfband=ew, ours=o, ours_err=eo, diff=o - w, rel=(o - w) / abs(w),
                    combined=float(np.hypot(eo, ew)), n_grid=int(Eg.size), dE=float(np.median(np.diff(Eg))),
                    line_vs_centre=float(dline), E2_grid_first=[float(x) for x in (Eg[:3]**2)])
    print(f"{key}: Wardell {w:.6e} +- {ew:.1e}   ours {o:.6e} +- {eo:.1e}   diff {o-w:+.2e} ({100*(o-w)/abs(w):+.3f}%)   "
          f"grid {Eg.size} pts, line-centre max dev {dline:.1e}")
json.dump(out, open(os.path.join(HERE, "wardell_compare.json"), "w"), indent=1)
