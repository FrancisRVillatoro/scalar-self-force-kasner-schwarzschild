r"""
Drivers for the plunge code.
  run_full:     release from rest at r*_0 (Barack-Burko initial data), exterior -> horizon -> r_min.
  run_interior: same worldline, charge created inside at r_s with a smooth switch-on (zero data).
Both return the particle quantities on every v-line of the grid (one-sided values and a-derivatives).
"""
import time
import numpy as np
from scipy.optimize import brentq
import plunge as P


def r0_from_rstar(rs0):
    return brentq(lambda r: r + 2 * np.log(r / 2 - 1) - rs0, 2.0 + 1e-12, rs0 + 10)


def run_full(h, lmax, r_min, rs0=40.0, q=1.0, nside=4, verbose=True):
    t0 = time.time()
    tr = P.FallFromRest(r0_from_rstar(rs0))
    grid = P.build_grid(tr, h, r_min)
    a, b, uu = grid["a"], grid["b"], grid["u"]
    si, sj, sZ = P.worldline_segments(tr, grid)
    eta, ap, ist = P.line_crossings(tr, grid)
    ceta, cbp, cjs, ilo, ihi = P.column_crossings(tr, grid, nside)
    L = lmax
    row = P.static_psi(L, P.node_radii(grid, "row"), tr.r0, q)
    col = P.static_psi(L, P.node_radii(grid, "col"), tr.r0, q)
    t1 = time.time()
    ells = np.arange(L + 1, dtype=float)
    vP, vM, dP, dM, cbuf = P.march(ells, q, a, b, uu, tr.v_end, si, sj, sZ, row, col, ap, ist, cjs, ilo, ihi, nside)
    cP, cM, cdP, cdM = P.column_extract(cbuf, b, cbp, cjs, nside)
    t2 = time.time()
    if verbose:
        print(f"full run h={h} lmax={lmax} r_min={r_min}: grid {a.size}x{b.size}, setup {t1-t0:.1f}s, "
              f"march {t2-t1:.1f}s; source check {sZ.sum():.10f} vs {np.sqrt(tr.r0/2)*(grid['eta_last']-0):.10f}",
              flush=True)
    return dict(eta=eta, vP=vP, vM=vM, dP=dP, dM=dM, ceta=ceta, cP=cP, cM=cM, cdP=cdP, cdM=cdM,
                ells=ells, r0=tr.r0, h=h, r_min=r_min, NU=a.size, NV=b.size, kind="full", rs0=rs0)


def run_interior(N, lmax, r_min, r_s, switch_tau, rs0=40.0, q=1.0, nside=4, verbose=True):
    t0 = time.time()
    tr = P.FallFromRest(r0_from_rstar(rs0))
    eta_s = float(tr.eta_of_r(r_s))
    grid = P.build_grid(tr, None, r_min, eta_start=eta_s, mode="interior", N=N)
    a, b, uu = grid["a"], grid["b"], grid["u"]
    si, sj, sZ = P.worldline_segments(tr, grid, switch_tau=switch_tau)
    eta, ap, ist = P.line_crossings(tr, grid)
    ceta, cbp, cjs, ilo, ihi = P.column_crossings(tr, grid, nside)
    nl = lmax + 1
    row = np.zeros((nl, a.size)); col = np.zeros((nl, b.size))
    t1 = time.time()
    ells = np.arange(nl, dtype=float)
    vP, vM, dP, dM, cbuf = P.march(ells, q, a, b, uu, tr.v_end, si, sj, sZ, row, col, ap, ist, cjs, ilo, ihi, nside)
    cP, cM, cdP, cdM = P.column_extract(cbuf, b, cbp, cjs, nside)
    t2 = time.time()
    if verbose:
        print(f"interior run N={N} lmax={lmax} r_s={r_s} switch={switch_tau}: setup {t1-t0:.1f}s, "
              f"march {t2-t1:.1f}s", flush=True)
    return dict(eta=eta, vP=vP, vM=vM, dP=dP, dM=dM, ceta=ceta, cP=cP, cM=cM, cdP=cdP, cdM=cdM,
                ells=ells, r0=tr.r0, N=N, r_min=r_min, r_s=r_s, switch=switch_tau, kind="interior", rs0=rs0)


def save(res, fname):
    np.savez_compressed(fname, **{k: (np.asarray(v) if not isinstance(v, str) else np.array(v)) for k, v in res.items()})
