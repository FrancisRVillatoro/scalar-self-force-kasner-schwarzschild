r"""Exact-axis check: I(c=0) and I(c=1) from the mode code vs the closed form
I_axis(beta) = -2 pi^2 beta Gamma(3/2-1/beta)^2/Gamma(1-1/beta)^2, beta = b (c=0), a (c=1)."""
import numpy as np
from compute_C2 import I_of_c
from family_analysis import I_axis
print(f"{'p1':>7} {'axis':>5} {'beta':>6} {'code':>16} {'closed form':>16} {'rel.diff':>9}")
for p1 in [-0.2, -0.1, 0.05, 0.1, 0.2, 0.25, 1/3, 0.4, 0.45, 0.55, 0.6]:
    p2 = 0.5 * (1 - p1); a = 2 * (1 - p1); b = 1 + p1
    I, _ = I_of_c(np.array([0.0, 1.0]), p1, p2, 0.125, 1e-12, 100.0)
    for lab, val, beta in (("c=0", I[0], b), ("c=1", I[1], a)):
        ex = I_axis(beta)
        print(f"{p1:+7.3f} {lab:>5} {beta:6.3f} {val:+16.10f} {ex:+16.10f} {abs(val-ex)/abs(ex):9.1e}")
