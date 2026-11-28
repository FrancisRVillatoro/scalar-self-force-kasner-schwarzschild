r"""
Merges the reduced results of the full-history tasks (OUT/<name>.npz) into d1_modes.npz, writes a summary
of the runs and packs both, with the task results and logs, into DOWN/d1_results.tar.gz.

    python d1_merge.py BASE        (BASE contains code/, out/, logs/, down/)

d1_modes.npz holds, for the fine (f) and coarse (c) meshes and l = 41..640: psi_f, psi_c [l, radius],
reg_f, reg_c [component a/b, l, radius] (regularized force modes f^l - B), jump_f, jump_c (relative residual
of the jump condition), h_f, h_c [l] (step of the run that gave each l); R_EVAL; tasks (JSON).
"""
import json
import os
import sys
import tarfile
import time

import numpy as np


def read_tasks(path):
    tasks = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if not p or p[0].startswith("#"):
                continue
            tasks.append(dict(name=p[0], lo=int(p[1]), hi=int(p[2]), h=float(p[3]), cpus=int(p[4]), mem=p[5],
                              time=p[6]))
    return tasks


def tail(path, n=15):
    try:
        with open(path, errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return "(no log)\n"


def main():
    base = sys.argv[1]
    code, out, logs, down = (os.path.join(base, d) for d in ("code", "out", "logs", "down"))
    os.makedirs(down, exist_ok=True)
    tasks = read_tasks(os.path.join(code, "d1_tasks.txt"))
    jobs = {}
    if os.path.exists(os.path.join(logs, "jobs.txt")):
        with open(os.path.join(logs, "jobs.txt")) as f:
            jobs = dict(line.split()[:2] for line in f if line.strip())
    lmin = min(t["lo"] for t in tasks); lmax = max(t["hi"] for t in tasks)
    ells = np.arange(lmin, lmax + 1)
    nr = 46
    merged = {}
    for m in "fc":
        merged[f"psi_{m}"] = np.full((ells.size, nr), np.nan)
        merged[f"reg_{m}"] = np.full((2, ells.size, nr), np.nan)
        merged[f"jump_{m}"] = np.full((2, ells.size, nr), np.nan)
        merged[f"h_{m}"] = np.full(ells.size, np.nan)
    meta, lines, missing = [], [], []
    R_EVAL = None
    for t in tasks:
        f = os.path.join(out, t["name"] + ".npz")
        if not os.path.exists(f):
            missing.append(t["name"])
            continue
        d = np.load(f)
        m = t["name"][-1]
        sl = slice(int(d["lo"]) - lmin, int(d["hi"]) - lmin + 1)
        merged[f"psi_{m}"][sl] = d["psi"]
        merged[f"reg_{m}"][:, sl] = d["reg"]
        merged[f"jump_{m}"][:, sl] = d["jump_rel"]
        merged[f"h_{m}"][sl] = float(d["h"])
        R_EVAL = d["R_EVAL"]
        sc = d["source_check"]
        outer = d["R_EVAL"] >= 0.01
        info = dict(name=t["name"], job=jobs.get(t["name"], ""), lo=int(d["lo"]), hi=int(d["hi"]), h=float(d["h"]),
                    NU=int(d["NU"]), NV=int(d["NV"]), threads=int(d["threads"]), host=str(d["host"]), cpu=str(d["cpu"]),
                    compiler=str(d["compiler"]), numpy=str(d["numpy"]), t_setup=float(d["t_setup"]),
                    t_march=float(d["t_march"]), t_raw=float(d["t_raw"]), t_reduce=float(d["t_reduce"]),
                    peak_gb=float(d["peak_gb"]), source_check=[float(sc[0]), float(sc[1])],
                    jump_outer=float(np.nanmax(d["jump_rel"][:, :, outer])), jump_all=float(np.nanmax(d["jump_rel"])))
        meta.append(info)
        lines.append(f"{info['name']:4s} {info['job']:>9s} l={info['lo']:3d}-{info['hi']:3d} h={info['h']:.7g} "
                     f"lh={info['h'] * info['hi']:.3f} grid {info['NU']}x{info['NV']} ({(info['NU'] - 1) * (info['NV'] - 1):.3e} cells) "
                     f"{info['threads']:2d} thr  setup {info['t_setup']:6.0f} s  march {info['t_march']:7.0f} s  "
                     f"raw {info['t_raw']:4.0f} s  reduce {info['t_reduce']:4.0f} s  peak {info['peak_gb']:5.1f} GB  "
                     f"source {abs(sc[0] / sc[1] - 1):.1e}  jump {info['jump_outer']:.1e} (r>=0.01) {info['jump_all']:.1e} (all)  "
                     f"{info['host']} | {info['cpu']}")
    np.savez(os.path.join(down, "d1_modes.npz"), ells=ells, R_EVAL=R_EVAL if R_EVAL is not None else np.full(nr, np.nan),
             tasks=json.dumps(meta), **merged)
    with open(os.path.join(down, "d1_summary.txt"), "w") as s:
        s.write(f"Full-history plunge runs, l = {lmin}..{lmax}; merged {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        s.write(f"tasks completed: {len(meta)} of {len(tasks)}\n\n")
        s.write("\n".join(lines) + "\n")
        if meta:
            s.write(f"\ncompiler: {meta[0]['compiler']}; NumPy {meta[0]['numpy']}\n")
        if R_EVAL is not None:
            s.write("\nrelative fine-coarse difference of psi_l (median over the l of each block) at r = "
                    + ", ".join(f"{R_EVAL[k]:.4g}" for k in (0, 15, 30, 45)) + ":\n")
            for t in tasks:
                if t["name"][-1] != "f":
                    continue
                sl = slice(t["lo"] - lmin, t["hi"] - lmin + 1)
                pf, pc = merged["psi_f"][sl], merged["psi_c"][sl]
                with np.errstate(invalid="ignore", divide="ignore"):
                    rd = np.abs(pf - pc) / np.abs(pf)
                s.write(f"  l={t['lo']}-{t['hi']}: " + ", ".join(f"{np.nanmedian(rd[:, k]):.2e}" for k in (0, 15, 30, 45)) + "\n")
        for name in missing:
            s.write(f"\nMISSING {name} (job {jobs.get(name, '?')}); end of its log:\n")
            s.write(tail(os.path.join(logs, name + ".out")))
    arc = os.path.join(down, "d1_results.tar.gz")
    with tarfile.open(arc, "w:gz") as tf:
        tf.add(os.path.join(down, "d1_modes.npz"), arcname="d1_results/d1_modes.npz")
        tf.add(os.path.join(down, "d1_summary.txt"), arcname="d1_results/d1_summary.txt")
        for t in tasks:
            for src, dst in ((os.path.join(out, t["name"] + ".npz"), f"d1_results/out/{t['name']}.npz"),
                             (os.path.join(logs, t["name"] + ".out"), f"d1_results/logs/{t['name']}.out")):
                if os.path.exists(src):
                    tf.add(src, arcname=dst)
        if os.path.exists(os.path.join(logs, "jobs.txt")):
            tf.add(os.path.join(logs, "jobs.txt"), arcname="d1_results/logs/jobs.txt")
    print(f"merged {len(meta)} of {len(tasks)} tasks into {arc}")


if __name__ == "__main__":
    main()
