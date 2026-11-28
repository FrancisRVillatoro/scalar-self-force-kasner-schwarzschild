r"""I/O helpers for the interior runs: load psi_l(r*) and interpolate onto a common r grid."""
import numpy as np
from scipy.interpolate import CubicSpline

def load(fname):
    """returns r* (decreasing), psi[l, row] (average of the two one-sided extractions), ells."""
    d = np.load(fname)
    psi = d["psi"]; r = d["rstar"]; ells = d["ells"]
    ok = np.all(np.isfinite(psi), axis=0)
    return r[ok], psi[:, ok], ells

def on_common_grid(r, psi, rgrid):
    """cubic-spline interpolation of each psi_l in ln r."""
    x = np.log(r[::-1]); P = psi[:, ::-1]
    out = np.empty((psi.shape[0], rgrid.size))
    for l in range(psi.shape[0]):
        out[l] = CubicSpline(x, P[l])(np.log(rgrid))
    return out
