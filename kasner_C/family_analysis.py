r"""
Analysis of the scan C(p1) along (p1, p2, p2), p1 + 2 p2 = 1.
  * table: best value (R2), error = max(|R2 - R1|, IR floor), remainder, split c<1/2 / c>1/2;
  * validation of the axis values I(c=0), I(c=1) against the closed forms
        I_axis(beta) = -2 pi^2 beta Gamma(3/2 - 1/beta)^2 / Gamma(1 - 1/beta)^2,
    beta = b = 1 + p1 on k_z = 0 (valid for b > 2/3) and beta = a = 2(1 - p1) on k_perp = 0 (a > 2/3);
  * isotropic point against C_iso = -(4/3) Gamma(3/4)^2 / Gamma(1/4)^2;
  * zero crossing near p1 = -1/3 (local cubic fit), behaviour near p1 = 1, stationarity at p1 = 1/3;
  * local Ricci part of C: C_loc = (sum p_i^2 - 1)/12 = (3 p1 + 1)(p1 - 1)/24 (from [V] = R/12, xi = 0).
Usage: python3 family_analysis.py family_scan.json [family_ir.json]
"""
import sys, json
import numpy as np
import mpmath as mp

IR_FLOOR = 4e-9      # kappa_min = 1e-6 truncation, maximal at the isotropic point (isotropic_check / iso_1d_test)

def I_axis(beta):
    beta = mp.mpf(beta)
    if beta <= mp.mpf(2) / 3:
        return float("nan")
    return float(-2 * mp.pi**2 * beta * mp.gamma(mp.mpf(3) / 2 - 1 / beta)**2 * mp.rgamma(1 - 1 / beta)**2)

C_ISO = float(-mp.mpf(4) / 3 * mp.gamma(mp.mpf(3) / 4)**2 / mp.gamma(mp.mpf(1) / 4)**2)

def load(fname):
    raw = json.load(open(fname))
    rows = {}
    for tag, r in raw.items():
        rows.setdefault(round(r["p1"], 6), {})[r["res"]] = r
    return rows

def table(rows, ir=None):
    out = []
    for p1 in sorted(rows):
        d = rows[p1]
        if "R2" not in d or "R1" not in d:
            continue
        r1, r2 = d["R1"], d["R2"]
        err = max(abs(r2["C"] - r1["C"]), IR_FLOOR)
        p2 = 0.5 * (1 - p1)
        sp2 = p1**2 + 2 * p2**2
        e = dict(p1=p1, p2=p2, sum_p2=sp2, C=r2["C"], err=err, dR=abs(r2["C"] - r1["C"]),
                 rem=r2["remainder"], C_lo=r2["C_lo"], C_hi=r2["C_hi"] + r2["remainder"],
                 C_loc=(sp2 - 1) / 12, g_end=r2["g_end"], max_steps=max(r1["max_steps"], r2["max_steps"]),
                 I_c0=r2["I_c0"], I_c1=r2["I_c1"], c_last=r2["c_last"],
                 I0_exact=I_axis(1 + p1), I1_exact=I_axis(2 * (1 - p1)), physical=bool(p1 >= -1 / 3 - 1e-9))
        if ir is not None and p1 in ir:
            e["C_kmin1e-8"] = ir[p1]
        out.append(e)
    return out

def zero_crossing(tab, key="C"):
    pts = [(e["p1"], e[key]) for e in tab if -0.36 <= e["p1"] <= -0.31]
    x = np.array([p for p, _ in pts]); y = np.array([c for _, c in pts])
    roots = {}
    for deg in (2, 3):
        if x.size > deg:
            co = np.polyfit(x, y, deg)
            r = np.roots(co)
            r = r[np.isreal(r)].real
            r = r[(r > -0.36) & (r < -0.31)]
            roots[deg] = float(r[0]) if r.size else float("nan")
    slope = np.polyfit(x, y, 1)[0] if x.size > 1 else float("nan")
    return roots, float(slope), x.size

if __name__ == "__main__":
    rows = load(sys.argv[1])
    ir = None
    if len(sys.argv) > 2:
        irraw = json.load(open(sys.argv[2]))
        ir = {round(v["p1"], 6): v["C"] for v in irraw.values()}
    tab = table(rows, ir)
    print(f"{'p1':>8} {'sum p^2':>7} {'C':>16} {'err':>8} {'|R2-R1|':>8} {'remainder':>10} {'C(c<1/2)':>11} {'C(c>1/2)':>11}"
          f" {'C_loc':>9} {'I(0) num/exact':>22} {'I(1) num/exact':>22}")
    for e in tab:
        i0 = f"{e['I_c0']:+.4e}/{e['I0_exact']:+.4e}" if np.isfinite(e["I0_exact"]) else f"{e['I_c0']:+.3e}/  diverges"
        i1 = f"{e['I_c1']:+.4e}/{e['I1_exact']:+.4e}" if np.isfinite(e["I1_exact"]) else f"{e['I_c1']:+.3e}/  diverges"
        flag = "" if e["physical"] else "  (formal)"
        print(f"{e['p1']:+8.4f} {e['sum_p2']:7.4f} {e['C']:+16.11f} {e['err']:8.1e} {e['dR']:8.1e} {e['rem']:+10.2e}"
              f" {e['C_lo']:+11.6f} {e['C_hi']:+11.6f} {e['C_loc']:+9.5f} {i0:>22} {i1:>22}{flag}")
    iso = [e for e in tab if abs(e["p1"] - 1 / 3) < 1e-6][0]
    print(f"\nisotropic point: C = {iso['C']:+.12f}, closed form {C_ISO:+.12f}, diff {iso['C'] - C_ISO:+.2e}")
    roots, slope, n = zero_crossing(tab)
    roots1, _, _ = zero_crossing([dict(p1=r["p1"], C=rows[round(r['p1'], 6)]["R1"]["C"]) for r in tab])
    fmt = lambda v: "n/a" if v is None else f"{v:.7f}"
    print(f"zero crossing near -1/3 ({n} points): quadratic {fmt(roots.get(2))}, cubic {fmt(roots.get(3))}"
          f" (R1 data: {fmt(roots1.get(3))}); local slope dC/dp1 = {slope:+.4f}")
    near1 = [e for e in tab if e["p1"] >= 0.8]
    print("near Milne: C/(1-p1) =", ", ".join(f"{e['p1']:.2f}: {e['C']/(1-e['p1']):+.4f}" for e in near1))
    sel = [e for e in tab if 0.2 <= e["p1"] <= 0.45]
    co = np.polyfit([e["p1"] - 1 / 3 for e in sel], [e["C"] for e in sel], 4)
    print(f"around p1 = 1/3: dC/dp1 = {co[-2]:+.2e} (should vanish by isotropy), d2C/dp1^2/2 = {co[-3]:+.4f}")
    imin = int(np.argmin([e["C"] for e in tab]))
    print(f"grid minimum of C at p1 = {tab[imin]['p1']:.4f}: {tab[imin]['C']:+.10f}")
    json.dump(dict(table=tab, C_iso_closed=C_ISO, zero_crossing=roots, zero_crossing_R1=roots1, slope_at_zero=slope),
              open("family_results.json", "w"), indent=1)
