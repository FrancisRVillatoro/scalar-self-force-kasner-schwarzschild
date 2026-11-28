"""Check of the C kernels against the production (Numba) Kasner integrator."""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "kasner_C"))
import d3_lib as L
from fastmodes import batch_phi as batch_ref
from compute_C import uv_tail as uv_ref
os.makedirs(os.path.join(HERE, "build"), exist_ok=True)
LIB = os.path.join(HERE, "build", "libd3_test.so")
L.build_lib(LIB); L.load_lib(LIB)
p1, p2 = -1/3, 2/3
rng = np.random.default_rng(3)
u = rng.uniform(np.log(1e-10), np.log(100), 3000); w = np.concatenate([rng.uniform(0, 1, 2990), [0.0, 1.0, 1e-6, 2e-6, 0.5, 0.999, 1e-3, 0.02, 0.3, 0.7]])
k = np.exp(u); c = w**4
A = (k*c)**2; B = k**2*(1-c**2)
t0 = time.time(); ph, s0, st = L.batch_phi(A, B, p1, p2); t1 = time.time()
pr, s0r, str_ = batch_ref(A, B, p1, p2); t2 = time.time()
D = ph - 4*np.pi/k**2; Dr = pr - 4*np.pi/k**2
print(f"C kernel {t1-t0:.2f}s, numba {t2-t1:.2f}s; s0 identical: {np.array_equal(s0, s0r)}; steps identical: {np.array_equal(st, str_)}")
print("max |phi - ref|/|phi|:", np.max(np.abs(ph-pr)/np.abs(pr)), " bitwise equal fraction:", np.mean(ph == pr))
print("max |k^3 (D - Dr)|:", np.max(np.abs(k**3*(D-Dr))))
cc = np.linspace(0, 1, 50)
print("uv_tail max diff:", np.max(np.abs(L.uv_tail(cc, 8/3, 2/3, 100.0) - uv_ref(cc, 8/3, 2/3, 100.0))))
