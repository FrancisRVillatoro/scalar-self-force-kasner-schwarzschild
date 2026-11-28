"""Production runs of the interior mode evolution; saves psi_l at the worldline."""
import sys, time
import numpy as np
from schw_interior import run

r0 = float(sys.argv[1]); rmin = float(sys.argv[2]); lmax = int(sys.argv[3])
Ns = [int(x) for x in sys.argv[4].split(",")]
switch = float(sys.argv[5]) if len(sys.argv) > 5 else 2.0
for N in Ns:
    t0 = time.time()
    res = run(r0=r0, rmin=rmin, N=N, lmax=lmax, switch=switch)
    psi = 0.5 * (res["psiL"] + res["psiR"])
    dLR = np.nanmax(np.abs(res["psiL"] - res["psiR"]))
    np.savez(f"schw_r0{r0:g}_rmin{rmin:g}_N{N}_L{lmax}_sw{switch:g}.npz", rstar=res["rstar"], tau_s=res["tau_s"],
             psi=psi, psiL=res["psiL"], psiR=res["psiR"], ells=res["ells"])
    print(f"   saved N={N}  (max |left-right| = {dLR:.2e}, {time.time()-t0:.0f}s)", flush=True)
