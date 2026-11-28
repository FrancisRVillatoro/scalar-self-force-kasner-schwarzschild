"""Full-history runs (release from rest at r*_0 = 40M with static initial data)."""
import sys
from runner import run_full, save
LMAX = int(sys.argv[1]); r_min = float(sys.argv[2])
for h in [float(x) for x in sys.argv[3].split(",")]:
    res = run_full(h, LMAX, r_min)
    save(res, f"full_h{h:g}_L{LMAX}_rmin{r_min:g}.npz")
