"""Run the switch-on differences on a tensor grid and save the raw node data.
Usage: python3 d2_run.py CASE TAG DELTA BETA FA [OMEGA_START RTOL]
  CASE in the table below; DELTA = duration of the switch-on in s; BETA = parameter of the bump (20 in the
  article); FA divides the panel widths (refinement); OMEGA_START and RTOL default to 50 and 1e-11.
Runs of the article:
  kas kasD4b20 4 20 1      kas kasD2b20 2 20 1      mil milD4b20 4 20 1
  kasbase kasD4b20_f1 4 20 1      kasbase kasD4b20_f2 4 20 2      (refinement test on the base domain)
Writes raw_TAG.npz and res_TAG.json."""
import sys, time, json
import numpy as np
from d2_core import run_nodes
from d2_grid import composite, tensor, differences

SON = np.log([10.0, 100.0, 1e3, 1e4, 1e5, 1e6])
ASYM = [20.0, 30.0, 40.0]          # extra output times -t for the asymptotic coefficients
CASES = {
    # Kasner (Schwarzschild exponents); a and b in logarithmic variables
    "kas": dict(p1=-1/3, p2=2/3, a_log=True, asym=True,
                a_breaks=[-28, -4, 2, 5.6, 7.0], a_widths=[2, 0.5, 0.25, 0.125],
                b_breaks=[-18, -4, 2, 4.5, 5.5], b_widths=[2, 0.5, 0.125, 0.125]),
    # Schwarzschild exponents on the smaller base domain, for the refinement test (FA = 1 and 2)
    "kasbase": dict(p1=-1/3, p2=2/3, a_log=True, asym=False,
                    a_breaks=[-24, -4, 2, 5.6], a_widths=[2, 0.5, 0.25],
                    b_breaks=[-16, -4, 2, 4.5], b_widths=[2, 0.5, 0.125]),
    # Milne; a = k_z unscaled, linear variable
    "mil": dict(p1=1.0, p2=0.0, a_log=False, asym=False, son=np.log([10.0, 100.0, 1e3]),
                a_breaks=[0, 20], a_widths=[0.25],
                b_breaks=[-14, -4, 2, 6], b_widths=[2, 0.5, 0.125]),
}

def build(case, fa=1.0):
    c = CASES[case]
    ra = composite(c["a_breaks"], [w / fa for w in c["a_widths"]])
    rb = composite(c["b_breaks"], [w / fa for w in c["b_widths"]])
    return tensor(ra, rb, c["a_log"])

def main(case, tag, Delta, beta, fa, son=SON, Omega_start=50.0, N_ic=12, rtol=1e-11, chunk=20000):
    c = CASES[case]
    a, b, W, PA, PB = build(case, fa)
    if "son" in c:
        son = c["son"]
    nphys = len(son)
    if c["asym"]:
        son = np.concatenate([son, ASYM])
    out = np.zeros((a.size, len(son), 4)); steps = np.zeros((a.size, 2), np.int64)
    t0 = time.time()
    for i in range(0, a.size, chunk):
        sl = slice(i, min(i + chunk, a.size))
        out[sl], steps[sl], _ = run_nodes(a[sl], b[sl], c["p1"], c["p2"], Delta, son, beta=beta,
                                          Omega_start=Omega_start, N_ic=N_ic, rtol=rtol)
    dt = time.time() - t0
    res = {}
    for kmin in (0.0, 1e-8, 1e-6):
        dC, dG, IC, IG = differences(a, b, W, out[:, :nphys], son[:nphys], c["p1"], c["p2"], kmin)
        res[f"{kmin:g}"] = dict(dC=dC.tolist(), dG=dG.tolist(), IC=IC.tolist(), IG=IG.tolist())
    # gross integrals (scale of the cancellation)
    al1 = 2 * (1 - c["p1"])
    res["grossC"] = [float(np.sum(np.abs(W * out[:, j, 0]))) for j in range(nphys)]
    res["grossG"] = [float(np.sum(np.abs(W * (out[:, j, 1] - a * a * np.exp((1 - al1) * s) * out[:, j, 0]))))
                     for j, s in enumerate(son[:nphys])]
    if c["asym"]:
        # late-time form u = c0 + c1 t, v = c0' + c1' t: I(s_on) -> A s_on + B
        IC_a = [float(np.sum(W * out[:, j, 0])) for j in range(nphys, len(son))]
        IG_a = [float(np.sum(W * out[:, j, 1])) for j in range(nphys, len(son))]
        AC = (IC_a[2] - IC_a[1]) / (ASYM[2] - ASYM[1]); BC = IC_a[1] - ASYM[1] * AC
        AG = (IG_a[2] - IG_a[1]) / (ASYM[2] - ASYM[1]); BG = IG_a[1] - ASYM[1] * AG
        res["asym"] = dict(t=ASYM, IC=IC_a, IG=IG_a, AC=AC, BC=BC, AG=AG, BG=BG,
                           checkC=IC_a[0] - (AC * ASYM[0] + BC), checkG=IG_a[0] - (AG * ASYM[0] + BG))
    meta = dict(case=case, tag=tag, Delta=Delta, beta=beta, gamma=0.05, fa=fa, son=list(son),
                Omega_start=Omega_start, N_ic=N_ic, rtol=rtol, nodes=int(a.size), seconds=dt,
                maxsteps=[int(steps[:, 0].max()), int(steps[:, 1].max())], res=res)
    np.savez(f"raw_{tag}.npz", a=a, b=b, W=W, PA=PA, PB=PB, out=out, son=son)
    json.dump(meta, open(f"res_{tag}.json", "w"), indent=1)
    print(f"{tag}: {a.size} nodes in {dt:.1f}s; gross C {res['grossC']}, gross G {res['grossG']}")
    if c["asym"]:
        r = res["asym"]
        print(f"  asymptotic: I_C -> {r['AC']:+.8f} s_on {r['BC']:+.8f} (check at 20: {r['checkC']:+.1e}); "
              f"I_G -> {r['AG']:+.8f} s_on {r['BG']:+.8f} (check {r['checkG']:+.1e})")
    for j, s in enumerate(son[:nphys]):
        r = res["0"]
        print(f"  T_on=1e{np.log10(np.exp(s)):.0f}: I_C={r['IC'][j]:+.10e} dC={r['dC'][j]:+.8e} "
              f"I_G={r['IG'][j]:+.10e} dG={r['dG'][j]:+.8e}")
    return meta

if __name__ == "__main__":
    case, tag = sys.argv[1], sys.argv[2]
    Delta, beta, fa = float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
    extra = {}
    if len(sys.argv) > 6:
        extra["Omega_start"] = float(sys.argv[6])
    if len(sys.argv) > 7:
        extra["rtol"] = float(sys.argv[7])
    main(case, tag, Delta, beta, fa, **extra)
