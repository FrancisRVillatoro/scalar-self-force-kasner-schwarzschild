r"""
One task of the full-history campaign: plunge run for the multipoles l = lo..hi with step h (release from
rest at r*_0 = 40M, end at r = 0.001M), reduced to psi_l and to the regularized force modes f^l - B at the
46 interior radii of d1_lib.R_EVAL.  The kernels are compiled on the node that runs the task.

    python d1_block.py --name T5f --lo 481 --hi 640 --h 5.859375e-4 --out OUT --raw RAW --build BUILD

Writes OUT/<name>.npz (reduced data and run information) and RAW/<name>_raw.npz (one-sided values and
derivatives of every mode at the crossings of the worldline with the grid lines, for later re-reductions).
"""
import argparse
import os
import platform
import resource
import shutil
import socket
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d1_lib as D                                                   # noqa: E402

RAW_KEYS = ("eta", "vP", "vM", "dP", "dM", "ceta", "cP", "cM", "cdP", "cdM", "ells")


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--lo", type=int, required=True)
    ap.add_argument("--hi", type=int, required=True)
    ap.add_argument("--h", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--rmin", type=float, default=0.001)
    ap.add_argument("--rs0", type=float, default=40.0)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--C", type=int, default=256)
    args = ap.parse_args()
    for d in (args.out, args.raw, args.build):
        os.makedirs(d, exist_ok=True)

    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        sys.exit("no C compiler (gcc or cc) found on this node")
    lib = os.path.join(args.build, f"libd1_{args.name}.so")
    compiler = D.build_lib(lib, cc=cc)
    D.load_lib(lib)
    threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
    host, cpu = socket.gethostname(), cpu_model()
    print(f"{args.name}: l = {args.lo}..{args.hi}, h = {args.h:.7g}, host {host}, {cpu}, {threads} threads, "
          f"{compiler}, Python {platform.python_version()}, NumPy {np.__version__}", flush=True)

    res, tr = D.run_block(args.lo, args.hi, args.h, r_min=args.rmin, rs0=args.rs0, K=args.K, C=args.C,
                          log=lambda s: print(s, flush=True))
    t0 = time.time()
    np.savez(os.path.join(args.raw, f"{args.name}_raw.npz"), r0=res["r0"], h=res["h"], r_min=res["r_min"],
             rs0=args.rs0, **{k: res[k] for k in RAW_KEYS})
    t_raw = time.time() - t0
    t0 = time.time()
    red = D.reduce_block(res, tr)
    t_reduce = time.time() - t0
    jr = red["jump_rel"]
    outer = D.R_EVAL >= 0.01
    np.savez(os.path.join(args.out, f"{args.name}.npz"),
             name=args.name, lo=args.lo, hi=args.hi, h=args.h, r_min=args.rmin, rs0=args.rs0, r0=res["r0"],
             ells=res["ells"], R_EVAL=D.R_EVAL, psi=red["psi"], reg=red["reg"], jump_rel=jr, info=red["info"],
             NU=res["NU"], NV=res["NV"], t_setup=res["t_setup"], t_march=res["t_march"], t_raw=t_raw,
             t_reduce=t_reduce, peak_gb=peak_rss_gb(), source_check=res["source_check"], host=host, cpu=cpu,
             threads=threads, compiler=compiler, K=args.K, C=args.C, numpy=np.__version__,
             python=platform.python_version())
    print(f"{args.name}: done; raw save {t_raw:.0f} s, reduction {t_reduce:.1f} s, peak memory {peak_rss_gb():.2f} GB; "
          f"max relative jump residual {np.nanmax(jr[:, :, outer]):.2e} (r >= 0.01), {np.nanmax(jr):.2e} (all r)",
          flush=True)


if __name__ == "__main__":
    main()
