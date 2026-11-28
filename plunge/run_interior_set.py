"""Late-start interior runs (charge created inside the horizon with a smooth switch-on), all l <= LMAX."""
import sys
from runner import run_interior, save
r_s = float(sys.argv[1]); sw = float(sys.argv[2]); LMAX = int(sys.argv[3]); r_min = float(sys.argv[4])
for N in [int(x) for x in sys.argv[5].split(",")]:
    res = run_interior(N, LMAX, r_min, r_s, sw)
    save(res, f"int_rs{r_s:g}_sw{sw:g}_L{LMAX}_N{N}_rmin{r_min:g}.npz")
