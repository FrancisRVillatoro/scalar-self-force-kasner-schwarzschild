"""Full-history runs used for the exterior comparison with Barack and Burko (2000): l <= 25, r_min = 0.01."""
import sys
from runner import run_full, save
for h in [float(x) for x in sys.argv[1].split(",")]:
    res = run_full(h, 25, 0.01)
    save(res, f"ext_h{h:g}_L25.npz")
