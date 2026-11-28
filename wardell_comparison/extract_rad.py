"""Extract the curves of Fig. 9 of Wardell et al. (rad.pdf, matplotlib vector PDF) in data units.
Usage: python3 -I extract_rad.py <rad.pdf> <out.npz>"""
import sys
import numpy as np
import pymupdf

doc = pymupdf.open(sys.argv[1]); page = doc[0]
dr = page.get_drawings()
# axis calibration from the tick marks (PDF y grows downwards)
XT = np.array([72.309, 128.109, 183.909, 239.709, 295.509, 351.309, 407.109, 462.909, 518.709])
XV = np.array([0.96, 0.97, 0.98, 0.99, 1.00, 1.01, 1.02, 1.03, 1.04])
YT_top = np.array([166.075, 139.893, 113.711, 87.53, 61.348, 35.166]); YV_top = np.array([1.8, 1.9, 2.0, 2.1, 2.2, 2.3]) * 1e-3
YT_bot = np.array([350.58, 332.099, 313.617, 295.136, 276.655, 258.173, 239.692, 221.211])
YV_bot = np.array([-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5]) * 1e-4
# exact tick positions from the drawings themselves
def tick_x(idx):
    return np.array([dr[i]["items"][0][1].x for i in idx])
def tick_y(idx):
    return np.array([dr[i]["items"][0][1].y for i in idx])
xt = tick_x(range(4, 21, 2)); yt_top = tick_y(range(22, 33, 2)); yt_bot = tick_y([62, 65, 68, 71, 74, 77, 80, 82])
cx = np.polyfit(xt, XV, 1); ct = np.polyfit(yt_top, YV_top, 1); cb = np.polyfit(yt_bot, YV_bot, 1)
res = dict(xfit_resid=np.max(np.abs(np.polyval(cx, xt) - XV)), top_resid=np.max(np.abs(np.polyval(ct, yt_top) - YV_top)),
           bot_resid=np.max(np.abs(np.polyval(cb, yt_bot) - YV_bot)))
print("calibration residuals", res)

def path_points(d):
    pts = []
    for it in d["items"]:
        if it[0] == "l":
            if not pts:
                pts.append((it[1].x, it[1].y))
            pts.append((it[2].x, it[2].y))
        else:
            raise ValueError("unexpected item " + it[0])
    return np.array(pts)

out = {}
for name, idx, cal in [("phi_band", 2, ct), ("phi_line", 3, ct), ("ft_band", 40, cb), ("fr_band", 41, cb),
                       ("ft_line", 42, cb), ("fr_line", 43, cb)]:
    P = path_points(dr[idx])
    E = np.polyval(cx, P[:, 0]); V = np.polyval(cal, P[:, 1])
    out[name] = np.column_stack([E, V])
    print(name, P.shape, "E range", E.min(), E.max(), "first pts", np.round(out[name][:3], 8).tolist(), "last", np.round(out[name][-3:], 8).tolist())
np.savez(sys.argv[2], **out, cx=cx, ct=ct, cb=cb)
