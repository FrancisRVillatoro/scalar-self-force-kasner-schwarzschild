r"""
Joint convergence of the Kasner coefficient C in the infrared cut k_min and in the angular
resolution near the singular direction c -> 0, for the Schwarzschild exponents (-1/3, 2/3, 2/3).

    C = (1/(2 pi^2)) int_0^1 dc [ I_mid(c; k_min) - 4 pi k_min + I_UV(c) ],
    I_mid(c; k_min) = int_{k_min}^{k_c} k^2 [phi(0, k) - 4 pi/k^2] dk,   c = k_z/k,

as in compute_C.py of the Kasner code, with k_c = 100. The ln k panels are aligned with the decades, with
m panels per decade (m = 9 and 18, widths 0.256 and 0.128), from 1e-10 to k_c, so that every
k_min = 1e-6, ..., 1e-10 is a panel edge and all the cuts come from the same modes. The angular rules are
Gauss-Legendre in w = c^{1/4} with N = 10, 20 and 40 uniform panels, and the same rules with the first
panel [0, w_1] split geometrically into [0, w_1 2^{-10}], ..., [w_1/2, w_1]. The modes are computed once at
the union of the nodes of all the angular rules.

Usage: python3 d3_run.py --out OUT --build BUILD [--threads N]
"""
import os, sys, time, json, shutil, argparse
from math import pi, log
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d3_lib as L

P1, P2 = -1.0 / 3.0, 2.0 / 3.0
A1, A2 = 2 * (1 - P1), 2 * (1 - P2)
KC = 100.0
KMINS = [1e-6, 1e-7, 1e-8, 1e-9, 1e-10]
MS = [9, 18]                     # ln k panels per decade
NWS = [10, 20, 40]               # panels in w = c^{1/4}
JGEO = 10                        # geometric levels in the first w panel
NODES = 8


def k_rule(m):
    j = np.arange(12 * m + 1)
    edges = log(10.0) * (-10.0 + j / m)          # from ln 1e-10 to ln 1e2
    U, WU, PU = L.gl_panels(edges, NODES)
    return edges, U, WU, PU


def w_rules():
    """angular rules: name -> (w nodes, w weights); the shared panels have identical edges."""
    rules = {}
    for N in NWS:
        e = np.linspace(0.0, 1.0, N + 1)
        rules[f"N{N}"] = L.gl_panels(e, NODES)[:2]
        eg = np.concatenate([[0.0], e[1] * 2.0 ** -np.arange(JGEO, 0, -1), e[1:]])
        rules[f"N{N}g"] = L.gl_panels(eg, NODES)[:2]
    return rules


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--chunk", type=int, default=40)
    args = ap.parse_args()
    for d in (args.out, args.build):
        os.makedirs(d, exist_ok=True)
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        sys.exit("no C compiler (gcc or cc) found on this node")
    lib = os.path.join(args.build, "libd3.so")
    compiler = L.build_lib(lib, cc=cc)
    L.load_lib(lib)
    nthreads = os.environ.get("OMP_NUM_THREADS", "default")
    print(f"compiler: {compiler}; OMP_NUM_THREADS={nthreads}", flush=True)

    rules = w_rules()
    allw = np.concatenate([r[0] for r in rules.values()])
    wu = np.unique(allw)
    cu = wu**4
    index = {name: np.searchsorted(wu, r[0]) for name, r in rules.items()}
    for name, r in rules.items():
        assert np.array_equal(wu[index[name]], r[0])
    weights = {name: 4.0 * r[0]**3 * r[1] for name, r in rules.items()}     # dc = 4 w^3 dw
    uv = L.uv_tail(cu, A1, A2, KC)
    print(f"{cu.size} angular nodes (union of {len(rules)} rules), smallest c = {cu[cu > 0].min():.3e}", flush=True)

    res = {}; save = dict(w=wu, c=cu, uv=uv)
    for name in rules:
        save[f"idx_{name}"] = index[name]; save[f"wc_{name}"] = weights[name]
    for m in MS:
        edges, U, WU, PU = k_rule(m)
        npan = edges.size - 1
        k = np.exp(U)
        P = np.zeros((cu.size, npan))
        nsteps = 0; maxsteps = 0
        t0 = time.time()
        for i0 in range(0, cu.size, args.chunk):
            cc_ = cu[i0:i0 + args.chunk]
            KK, CC = np.meshgrid(k, cc_, indexing="xy")             # shape (nc, nk)
            A = (KK * CC)**2; B = KK**2 * (1 - CC**2)
            phi, s0, st = L.batch_phi(A.ravel(), B.ravel(), P1, P2)
            D = phi.reshape(KK.shape) - 4 * pi / KK**2
            g = (WU * k**3)[None, :] * D
            P[i0:i0 + cc_.size] = g.reshape(cc_.size, npan, NODES).sum(axis=2)
            nsteps += int(st.sum()); maxsteps = max(maxsteps, int(st.max()))
        dt = time.time() - t0
        print(f"m = {m}: {k.size} x {cu.size} = {k.size * cu.size} modes in {dt:.1f} s, "
              f"mean steps {nsteps / (k.size * cu.size):.0f}, max {maxsteps}", flush=True)
        save[f"P_m{m}"] = P; save[f"edges_m{m}"] = edges
        for kmin in KMINS:
            first = int(np.argmin(np.abs(edges - log(kmin))))
            assert abs(edges[first] - log(kmin)) < 1e-12
            Ic = P[:, first:].sum(axis=1) - 4 * pi * kmin + uv
            for name in rules:
                C = float(np.sum(weights[name] * Ic[index[name]]) / (2 * pi**2))
                res[f"m{m}_{name}_kmin{kmin:.0e}"] = C
        res[f"seconds_m{m}"] = dt
    np.savez(os.path.join(args.out, "d3_partial.npz"), **save)
    json.dump(res, open(os.path.join(args.out, "d3_C.json"), "w"), indent=1)

    # table: C for every rule and cut, and differences from the finest combination
    ref = res[f"m18_N40g_kmin{KMINS[-1]:.0e}"]
    lines = [f"Joint refinement: C for (p1,p2,p3) = (-1/3,2/3,2/3), k_c = {KC:g}; reference (m=18, N40g, k_min=1e-10) "
             f"C = {ref:+.13e}", "differences C - reference in units of 1e-12", ""]
    for m in MS:
        lines.append(f"m = {m} panels per decade in ln k")
        lines.append("rule    " + "".join(f"{f'kmin={x:.0e}':>14s}" for x in KMINS))
        for name in rules:
            row = "".join(f"{(res[f'm{m}_{name}_kmin{x:.0e}'] - ref) * 1e12:14.3f}" for x in KMINS)
            lines.append(f"{name:7s} {row}")
        lines.append("")
    txt = "\n".join(lines)
    print(txt, flush=True)
    open(os.path.join(args.out, "d3_summary.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
