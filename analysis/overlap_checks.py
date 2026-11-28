r"""
C5: checks of the full-history modes D1 (l = 41..640) against run F60 and against the late starts S1 to S4.

 1  F60 and D1 share 41 <= l <= 60 with four steps, h = M/80, M/160 (F60) and 3M/320, 3M/640 (D1): observed
    order of psi_l from the ratio of the two differences, [psi(M/80) - psi(M/160)]/[psi(3M/320) - psi(3M/640)]
    = (4/3)^p, at four radii; agreement of the two Richardson extrapolations against their mesh corrections
 2  late starts: sums of the hybrid (F60 for l <= 60, late start above, last mode 400) against the full history
    with the same last mode and continuation, in units of the error estimated for the hybrid and of the error of
    the full history; per mode, |S1 - FH| against the mesh correction of S1 and against |S1 - S2|
 3  jump conditions of the D1 modes (fine and coarse steps)
 4  data of the figure of transients at r = 0.0101M: |FH - S1|, |S1 - S2|, |S3 - S4| and the mesh corrections
Usage: python3 overlap_checks.py  ->  overlap_checks.json (stdout: log)
"""
import json
import numpy as np
from resum_lib import Plunge, FullHistory, plunge_defaults

NAMES = ("field", "u.f", "e.f")

if __name__ == "__main__":
    pl = Plunge()
    fh = FullHistory(pl)
    dval, derr, dsrc, res = plunge_defaults()
    r, rt = pl.r, pl.rt
    P = res["points"]
    eh = np.array([[p["hybrid"]["err"][i] for p in P] for i in range(3)])
    hh = np.array([[p["hybrid"]["hist"][i] for p in P] for i in range(3)])
    out = {}

    # ------------------------------------------------------------ 1. four steps for 41 <= l <= 60
    sl = slice(41, 61)
    Ff, Fb = pl.psiF["fine"][sl], pl.psiF["best"][sl]
    p80 = 4 * Ff - 3 * Fb; p160 = Ff                       # F60 coarse (h = M/80) and fine (h = M/160)
    p3_320, p3_640 = fh.psiD["coarse"][sl], fh.psiD["fine"][sl]
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = (p80 - p160) / (p3_320 - p3_640)
        order = np.log(ratio) / np.log(4.0 / 3.0)
    ks = [int(np.argmin(np.abs(r - x))) for x in (1.0, 0.1, 0.01, 0.0012)]
    out["order_41_60"] = {}
    print("1. observed order of psi_l, 41 <= l <= 60, from h = M/80, M/160 (F60) and 3M/320, 3M/640 (D1)")
    for k in ks:
        o = order[:, k]
        out["order_41_60"][f"{r[k]:.5g}"] = dict(min=float(np.nanmin(o)), max=float(np.nanmax(o)), mean=float(np.nanmean(o)),
                                                std=float(np.nanstd(o)), l=list(range(41, 61)), order=o.tolist())
        print(f"   r={r[k]:.4g}: order between {np.nanmin(o):.2f} and {np.nanmax(o):.2f}, mean {np.nanmean(o):.3f}, "
              f"std {np.nanstd(o):.3f}")
    # agreement of the Richardson values, field summands, where these modes enter the sums (8 r/tau_s >= 41)
    agree = []
    for k in range(r.size):
        if 8 * rt[k] < 41:
            continue
        d = np.abs(Fb[:, k] - fh.psiD["best"][sl, k])
        m = np.maximum(np.abs(Fb[:, k] - Ff[:, k]), np.abs(fh.psiD["best"][sl, k] - fh.psiD["fine"][sl, k]))
        agree.append(float(np.max(d) / np.max(m)))
    out["richardson_agreement_41_60"] = dict(max=max(agree), median=float(np.median(agree)), n=len(agree))
    print(f"   max |F60 - D1| / max mesh correction over 41 <= l <= 60, radii with 8 r/tau_s >= 41: median "
          f"{np.median(agree):.2f}, max {max(agree):.2f} (n = {len(agree)})")

    # ------------------------------------------------------------ 2. late starts
    v400 = fh.sums(c=8.0, Lmax=400)[0]
    rows = r <= 0.0725
    out["late"] = {}
    print("\n2. hybrid (late start above l = 60) against the full history, last mode 400, cut 8 r/tau_s, r <= 0.0725M")
    for run, lab in (("E", "S1"), ("G", "S2"), ("C", "S3"), ("D", "S4")):
        vX = pl.sums(c=8.0, Lmax=400, Fmesh="best", Smesh="best", run=run, Lsplice=60)[0]
        d = vX - v400
        o = {}
        for i, nm in enumerate(NAMES):
            o[nm] = dict(over_hybrid_err_max=float(np.nanmax(np.abs(d[i] / eh[i])[rows])),
                         over_hybrid_err_median=float(np.nanmedian(np.abs(d[i] / eh[i])[rows])),
                         over_fh_err_max=float(np.nanmax(np.abs(d[i] / derr[i])[rows])),
                         over_hist_max=float(np.nanmax(np.abs(d[i] / hh[i])[rows])))
        out["late"][lab] = o
        print(f"   {lab}: " + "; ".join(f"{nm} {o[nm]['over_hybrid_err_max']:.2f} (median {o[nm]['over_hybrid_err_median']:.2f})"
                                   f" hybrid errors, {o[nm]['over_fh_err_max']:.2f} full-history errors, "
                                   f"{o[nm]['over_hist_max']:.2f} history terms" for nm in NAMES))
    yE = pl.mode_arrays(Fmesh="best", Smesh="best", run="E", Lsplice=60)
    yEf = pl.mode_arrays(Fmesh="best", Smesh="fine", run="E", Lsplice=60)
    yG = pl.mode_arrays(Fmesh="best", Smesh="best", run="G", Lsplice=60)
    yFH = fh.mode_arrays()
    pm = []
    print("   per mode, 61 <= l <= min(8 r/tau_s, 400): max |S1 - FH| / max |S1 mesh correction| and / max |S1 - S2|")
    for k in range(r.size):
        Ls_ = min(int(round(8 * rt[k])), 400)
        if Ls_ < 70:
            continue
        s = slice(61, Ls_ + 1)
        row = dict(r=float(r[k]))
        for i, nm in enumerate(NAMES):
            d = np.abs(yE[i][s, k] - yFH[i][s, k]).max()
            row[nm] = dict(over_mesh=float(d / np.abs(yE[i][s, k] - yEf[i][s, k]).max()),
                           over_transient=float(d / np.abs(yE[i][s, k] - yG[i][s, k]).max()))
        pm.append(row)
    out["late_per_mode"] = pm
    for row in pm[::4]:
        print(f"     r={row['r']:.4g}: " + "; ".join(f"{nm} {row[nm]['over_mesh']:.2f} mesh, {row[nm]['over_transient']:.2f} "
                                                 f"transient" for nm in NAMES))
    for lo_r, hi_r in ((0.02, 0.0725), (0.0, 0.0065)):
        sel = [row for row in pm if lo_r < row["r"] <= hi_r]
        out[f"late_per_mode_{lo_r}_{hi_r}"] = {nm: dict(
            mesh=[min(x[nm]["over_mesh"] for x in sel), max(x[nm]["over_mesh"] for x in sel)],
            transient=[min(x[nm]["over_transient"] for x in sel), max(x[nm]["over_transient"] for x in sel)])
            for nm in NAMES}
        print(f"   {lo_r} < r <= {hi_r}: " + "; ".join(
            f"{nm} mesh [{out[f'late_per_mode_{lo_r}_{hi_r}'][nm]['mesh'][0]:.2f}, {out[f'late_per_mode_{lo_r}_{hi_r}'][nm]['mesh'][1]:.2f}]"
            f" transient [{out[f'late_per_mode_{lo_r}_{hi_r}'][nm]['transient'][0]:.2f}, {out[f'late_per_mode_{lo_r}_{hi_r}'][nm]['transient'][1]:.2f}]"
            for nm in NAMES))

    # ------------------------------------------------------------ 3. jump conditions of D1
    jf, jc = fh.jump["fine"], fh.jump["coarse"]
    out["jump"] = dict(fine_max=float(np.nanmax(jf)), coarse_max=float(np.nanmax(jc)),
                       fine_max_r19=float(np.nanmax(jf[:, :, 0])), fine_max_rmin=float(np.nanmax(jf[:, :, -1])),
                       ratio_median=float(np.nanmedian(jc / jf)))
    print(f"\n3. jump conditions of D1: max relative residual {np.nanmax(jf):.2e} (fine steps), {np.nanmax(jc):.2e} (coarse);"
          f" at r=1.9M {np.nanmax(jf[:, :, 0]):.2e}, at r=0.0012M {np.nanmax(jf[:, :, -1]):.2e}; median coarse/fine "
          f"{np.nanmedian(jc / jf):.2f}")

    # ------------------------------------------------------------ 4. transients at r = 0.0101M
    k = int(np.argmin(np.abs(r - 0.0101)))
    psiFH = fh.arrays()[0]
    fig = dict(r=float(r[k]), l=list(range(401)),
               FH_S1=np.abs(psiFH[:401, k] - pl.psiL["E"]["best"][:, k]).tolist(),
               S1_S2=np.abs(pl.psiL["E"]["best"][:, k] - pl.psiL["G"]["best"][:, k]).tolist(),
               S3_S4=np.abs(pl.psiL["C"]["best"][:, k] - pl.psiL["D"]["best"][:, k]).tolist(),
               mesh_S1=np.abs(pl.psiL["E"]["best"][:, k] - pl.psiL["E"]["fine"][:, k]).tolist(),
               mesh_FH=np.abs(psiFH[:401, k] - fh.arrays(Fm="fine", Dm="fine")[0][:401, k]).tolist())
    out["transients_fig"] = fig
    json.dump(out, open("overlap_checks.json", "w"), indent=1)
