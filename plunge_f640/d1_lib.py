r"""
Full-history plunge runs by blocks of multipoles, without Numba.

The numerical scheme is that of plunge.py and runner.run_full (diamond scheme on null grids regular at
the horizon, release from rest at r*_0 = 40M with static initial data).  Two parts are replaced:
  - the kernels march, column_extract and r_at, by their C versions in d1_kernels.c (OpenMP);
  - the static initial data, by a version in logarithmic scale that does not overflow for large l
    (P_l(r - 1) grows and Q_l(r_0 - 1) decreases like (2 r_0)^{-l}).
plunge.py and modes.py are imported unchanged; a stand-in module 'numba' turns their Numba decorators
into plain Python, which is only used for code paths replaced here.
"""
import ctypes
import os
import subprocess
import sys
import time
import types
from math import lgamma, log, pi, sqrt

import numpy as np

_shim = types.ModuleType("numba")
_shim.njit = lambda *a, **k: a[0] if (len(a) == 1 and callable(a[0]) and not k) else (lambda f: f)
_shim.prange = range
sys.modules["numba"] = _shim
# plunge.py and modes.py: next to this file on the cluster (flat code folder), or in ../plunge in the repository
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plunge"))

import plunge as P                                                  # noqa: E402
from modes import Kin, smoothed_gradients, force_modes             # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R_EVAL = np.geomspace(1.9, 1.2e-3, 46)
_LIB = None


# ----------------------------------------------------------------------------------------- C kernels
def build_lib(dest, src=os.path.join(HERE, "d1_kernels.c"), cc="gcc"):
    """compile the kernels into dest (shared library); returns the compiler version line."""
    cmd = [cc, "-O3", "-fopenmp", "-fPIC", "-shared", "-o", dest, src, "-lm"]
    subprocess.check_call(cmd)
    return subprocess.run([cc, "--version"], capture_output=True, text=True).stdout.splitlines()[0]


def load_lib(path):
    global _LIB
    lib = ctypes.CDLL(path)
    i64 = ctypes.c_int64; dbl = ctypes.c_double
    f8 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    i8 = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
    lib.march_c.argtypes = [i64, f8, dbl, i64, f8, f8, i64, f8, dbl, i64, i8, i8, f8, f8, f8, i8, i8, i8, i8, i64,
                            i64, i64, f8, f8, f8, f8, f8, f8, f8]
    lib.march_c.restype = ctypes.c_int
    lib.column_extract_c.argtypes = [i64, i64, i64, f8, f8, f8, i8, i64, f8, f8, f8, f8]
    lib.column_extract_c.restype = ctypes.c_int
    lib.r_at_vec.argtypes = [i64, f8, f8, f8]
    lib.r_at_vec.restype = None
    _LIB = lib
    return lib


def _c(x, dt=np.float64):
    return np.ascontiguousarray(x, dtype=dt)


def march(ells, q, a, b, uu, vc, seg_i, seg_j, seg_Z, init_row, init_col, ap, istar, jstar_col, ilo, ihi, nside,
          K=16, C=256):
    """same arguments and results as plunge.march; K lines per batch, chunks of C nodes (see d1_kernels.c)"""
    ells = _c(ells); nl = ells.size; NU1 = a.size; NV1 = b.size
    prev = _c(init_row).copy(); newv = np.zeros((nl, NU1))
    vP = np.full((nl, NV1), np.nan); vM = np.full((nl, NV1), np.nan)
    dP = np.full((nl, NV1), np.nan); dM = np.full((nl, NV1), np.nan)
    cbuf = np.full((nl, NU1, 2 * nside), np.nan)
    rc = _LIB.march_c(nl, ells, float(q), NU1, _c(a), _c(uu), NV1, _c(b), float(vc), int(seg_i.size),
                      _c(seg_i, np.int64), _c(seg_j, np.int64), _c(seg_Z), _c(init_col), _c(ap), _c(istar, np.int64),
                      _c(jstar_col, np.int64), _c(ilo, np.int64), _c(ihi, np.int64), int(nside), int(K), int(C),
                      prev, newv, vP, vM, dP, dM, cbuf)
    if rc != 0:
        raise RuntimeError(f"march_c failed ({rc})")
    return vP, vM, dP, dM, cbuf


def column_extract(cbuf, b, bp_col, jstar_col, nside):
    """same arguments and results as plunge.column_extract"""
    nl, NU1, _ = cbuf.shape
    cP = np.full((nl, NU1), np.nan); cM = np.full((nl, NU1), np.nan)
    cdP = np.full((nl, NU1), np.nan); cdM = np.full((nl, NU1), np.nan)
    rc = _LIB.column_extract_c(nl, NU1, b.size, cbuf, _c(b), _c(bp_col), _c(jstar_col, np.int64), int(nside),
                               cP, cM, cdP, cdM)
    if rc != 0:
        raise RuntimeError("column_extract_c failed")
    return cP, cM, cdP, cdM


def node_radii(grid, which):
    """same as plunge.node_radii"""
    a, b = grid["a"], grid["b"]
    if which == "row":
        A = _c(a); B = np.full(a.size, float(b[0]))
    else:
        A = np.full(b.size, float(a[0])); B = _c(b)
    out = np.empty(A.size)
    _LIB.r_at_vec(A.size, A, B, out)
    return out


# ------------------------------------------------------------------------------- static initial data
def _logQ(l, y):
    """log Q_l(y) for y >= 3, same hypergeometric series as plunge.legendre_Q (vectorized over y)."""
    y = np.atleast_1d(np.asarray(y, float))
    z = 1.0 / (y * y)
    lp = lgamma(l + 1.0) - lgamma(l + 1.5) + 0.5 * log(pi) - (l + 1.0) * np.log(2.0 * y)
    term = np.ones_like(y); s = np.ones_like(y)
    for k in range(400):
        term = term * (((l + 1.0) / 2.0 + k) * ((l + 2.0) / 2.0 + k) / ((l + 1.5 + k) * (k + 1.0))) * z
        s = s + term
        if np.all(np.abs(term) < 1e-17 * np.abs(s)):
            break
    return lp + np.log(s)


def _logP(lo, hi, x):
    """log|P_l(x)| and sign for l = lo..hi (forward recurrence with rescaling); shapes (hi-lo+1, n)."""
    x = np.atleast_1d(np.asarray(x, float))
    n = hi - lo + 1
    logp = np.empty((n, x.size)); sgn = np.empty((n, x.size))
    pm, pc = np.ones_like(x), x.copy()                     # P_0, P_1
    lsc = np.zeros_like(x)
    big = 1e250
    with np.errstate(divide="ignore"):
        for l in range(0, hi + 1):
            cur = pm if l == 0 else pc
            if l >= lo:
                logp[l - lo] = np.log(np.abs(cur)) + lsc
                sgn[l - lo] = np.sign(cur)
            if l >= 1:
                nxt = ((2 * l + 1) * x * pc - l * pm) / (l + 1)
                pm, pc = pc, nxt
                s = np.abs(pc) > big
                if np.any(s):
                    pc[s] /= big; pm[s] /= big; lsc[s] += log(big)
    return logp, sgn


def static_psi_block(lo, hi, r, r0, q=1.0):
    """r Phi_l, l = lo..hi, of a charge held at r0, at radii r: (2l+1) q sqrt(1-2/r0) r P_l(r_< - 1) Q_l(r_> - 1)."""
    r = np.atleast_1d(np.asarray(r, float))
    F0 = 1.0 - 2.0 / r0; x0 = r0 - 1.0
    ls = np.arange(lo, hi + 1)
    out = np.zeros((ls.size, r.size))
    inn = r <= r0; out_ = ~inn
    lP0, sP0 = _logP(lo, hi, np.array([x0]))
    lQ0 = np.array([_logQ(l, x0)[0] for l in ls])
    pref = (2 * ls + 1)[:, None] * q * sqrt(F0)
    if np.any(inn):
        lp, sg = _logP(lo, hi, r[inn] - 1.0)
        with np.errstate(under="ignore"):
            out[:, inn] = pref * r[inn][None, :] * sg * np.exp(lp + lQ0[:, None])
    if np.any(out_):
        lq = np.array([_logQ(l, r[out_] - 1.0) for l in ls])
        with np.errstate(under="ignore"):
            out[:, out_] = pref * r[out_][None, :] * sP0 * np.exp(lP0 + lq)
    return out


# ------------------------------------------------------------------------------------- block runner
def r0_from_rstar(rs0):
    from scipy.optimize import brentq
    return brentq(lambda r: r + 2 * np.log(r / 2 - 1) - rs0, 2.0 + 1e-12, rs0 + 10)


def run_block(lo, hi, h, r_min=0.001, rs0=40.0, q=1.0, nside=4, K=16, C=256, log=print):
    """full-history run for l = lo..hi with step h; same outputs as runner.run_full (rows = these l)."""
    t0 = time.time()
    tr = P.FallFromRest(r0_from_rstar(rs0))
    grid = P.build_grid(tr, h, r_min)
    a, b, uu = grid["a"], grid["b"], grid["u"]
    si, sj, sZ = P.worldline_segments(tr, grid)
    eta, ap, ist = P.line_crossings(tr, grid)
    ceta, cbp, cjs, ilo, ihi = P.column_crossings(tr, grid, nside)
    row = static_psi_block(lo, hi, node_radii(grid, "row"), tr.r0, q)
    col = static_psi_block(lo, hi, node_radii(grid, "col"), tr.r0, q)
    t1 = time.time()
    ells = np.arange(lo, hi + 1, dtype=float)
    vP, vM, dP, dM, cbuf = march(ells, q, a, b, uu, tr.v_end, si, sj, sZ, row, col, ap, ist, cjs, ilo, ihi, nside, K, C)
    del row, col
    cP, cM, cdP, cdM = column_extract(cbuf, b, cbp, cjs, nside)
    del cbuf
    t2 = time.time()
    chk = (sZ.sum(), np.sqrt(tr.r0 / 2) * grid["eta_last"])
    log(f"block l={lo}..{hi} h={h:.6g}: grid {a.size}x{b.size}, setup {t1-t0:.1f}s, march {t2-t1:.1f}s; "
        f"source check {chk[0]:.10f} vs {chk[1]:.10f}")
    return dict(eta=eta, vP=vP, vM=vM, dP=dP, dM=dM, ceta=ceta, cP=cP, cM=cM, cdP=cdP, cdM=cdM, ells=ells,
                r0=tr.r0, h=h, r_min=r_min, NU=a.size, NV=b.size, t_setup=t1 - t0, t_march=t2 - t1,
                source_check=np.array(chk)), tr


def reduce_block(res, tr, q=1.0):
    """psi_l and regularized force modes f^l - B (covariant a, b) at the 46 interior radii R_EVAL,
    with the same smoothed extraction as interior_analysis.modes_at; jump check with the true l."""
    nl = res["ells"].size
    eta_e = tr.eta_of_r(R_EVAL)
    kin = Kin(tr, eta_e)
    g = smoothed_gradients(res, tr, eta_e, lmax=nl - 1)
    fm = force_modes(kin, g, q)
    reg = fm["favg"] - kin.B(q)[:, None, :]
    ell = res["ells"][:, None]
    jump_exact = -(2 * ell + 1) * (q**2 / kin.r**2) * kin.e_cov[:, None, :]
    jump_rel = np.abs((fm["fP"] - fm["fM"]) - jump_exact) / np.abs(jump_exact)
    return dict(psi=g["psi"], reg=reg, jump_rel=jump_rel, info=g["info"])
