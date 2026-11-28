r"""Values read off Barack and Burko, Phys. Rev. D 62, 084040 (2000), Fig. 4B (fall from rest from
r*_0 = 40M): covariant f_t^RR (dashed) and f_{r*}^RR (solid) in units of q^2/M^2.  Read from the
300 dpi raster figure of the published PDF (axis calibrated on the tick marks; line width ~0.08e-4).
Reading uncertainty about +-0.05e-4 where the curves are flat, larger where they are steep (r < 2.8)."""
import numpy as np
R = np.array([2.5, 2.7, 3.0, 3.3, 3.6, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 20.0])
FT = 1e-4 * np.array([3.73, 3.34, 2.80, 2.36, 2.00, 1.64, 1.31, 1.075, 0.754, 0.535, 0.373, 0.216, 0.138, 0.067, 0.031])
FR = 1e-4 * np.array([-0.69, -1.66, -2.59, -2.95, -3.04, -2.93, -2.665, -2.34, -1.763, -1.339, -1.009, -0.606, -0.384, -0.215, -0.081])
FR_MIN = (-3.055e-4, 3.49)          # minimum of f_r* (value, r)
F_EH = (5.9e-4, 0.15e-4)            # common value of both components at the horizon (approx.)
