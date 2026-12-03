"""Tests of the pseudo-experiment forward model (spec tests 1-2).
1. identity: all distortions off -> each column is the nearest theory A_f(omega) at the bias points (up to scale)
2. kernels sum to 1; with noise off, I(V_set) = I_set exactly in every column
3. the gate -> nu map is inverted correctly (linear and quadratic)
python checks/check_pseudoexp.py runs/sweep_pos runs/sweep_neg ..."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from pseudoexp import (TheoryCascade, Grid, make_pseudo, nuisance_off, sample_params, DEFAULT_PRIOR, _kernel,
                       gate_to_nu, KB)

dirs = sys.argv[1:] or ["runs/sweep_neg", "runs/sweep_pos", "runs/redo"]
cas = TheoryCascade.load(*dirs)
gap = float(np.max(np.diff(cas.nu))) / 2 + 1e-3
ok = True

# 1. identity
p = nuisance_off()
pe = make_pseudo(cas, p, Grid.like(), np.random.default_rng(0), max_nu_gap=gap, noise=False)
worst = 0.0
for j, n in enumerate(pe["truth"]["nu_true"]):
    i = int(np.argmin(np.abs(cas.nu - n)))
    ref = np.interp(pe["bias"], cas.w, cas.Af[i])
    col = pe["didv"][:, j]
    a = col @ ref / (ref @ ref)
    worst = max(worst, np.max(np.abs(col - a * ref)) / np.max(np.abs(ref * a)))
print(f"1. identity: max relative deviation from nearest A_f = {worst:.2e}", "OK" if worst < 1e-9 else "FAIL")
ok &= worst < 1e-9

# 2. kernels and setpoint
x = np.arange(-400, 401) * 0.25
sums = [_kernel(x, "thermal", KB * 2.0).sum(), _kernel(x, "lockin", 1.5).sum(), _kernel(x, "gauss", 1.0).sum()]
ks = all(abs(s - 1) < 1e-12 for s in sums)
rng = np.random.default_rng(3)
p = sample_params(DEFAULT_PRIOR, rng)
pe = make_pseudo(cas, p, Grid.like(), rng, max_nu_gap=gap, noise=False)
Iset = np.array([np.interp(p["V_set"], pe["bias"], c) for c in pe["current"].T])
dev = np.max(np.abs(Iset - p["I_set"]))
print(f"2. kernel sums {np.round(sums, 12)}; max |I(V_set) - I_set| = {dev:.2e} nA", "OK" if ks and dev < 1e-9 else "FAIL")
ok &= ks and dev < 1e-9

# 3. gate map
nu = np.linspace(-3.8, 3.8, 50)
for c_nl in (0.0, 0.3):
    g = 0.4 + 9.5 * nu + c_nl * nu ** 2
    err = np.max(np.abs(gate_to_nu(g, 0.4, 9.5, c_nl) - nu))
    print(f"3. gate map c_nl={c_nl}: max error {err:.1e}", "OK" if err < 1e-9 else "FAIL")
    ok &= err < 1e-9
print("CHECK PSEUDOEXP", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
