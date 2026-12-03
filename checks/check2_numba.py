"""Check 2 - numba block-inversion k-sum vs the numpy reference (full 12x12 inversion).
Pre-registered: on saved converged points (incl. nu=+1.8 with a narrow peak at E_F), the relative max deviation of
dm, Gloc and Gf is < 1e-10, and nu, nf agree to 1e-12. Also reports timings (serial and parallel)."""
import os, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from thf import sample_BZ_direct, SBhamiltonian, mean_field_terms
from lattice import Lattice

CASES = [("runs/d01_pos/nu_+0.00.npz", 6), ("runs/d01_pos/nu_+0.40.npz", 6), ("runs/redo/nu_+1.80.npz", 6),
         ("runs/d01_pos/nu_+3.00.npz", 6), ("runs/s9_pos/nu_+1.00.npz", 9)]
NPROC = int(os.environ.get("IPT_NPROC", 12))
ok = True
for path, sl in CASES:
    r = np.load(ROOT / path, allow_pickle=True)
    w, sig, dm, mu, nf, beta = r["w"], r["sig"], r["dm"], float(r["mu"]), float(r["nf"]), float(r["beta"])
    ks, wts = sample_BZ_direct(sl)
    lat = Lattice(ks, wts, SBhamiltonian(), w, beta)
    Hmf = mean_field_terms({"up": dm, "down": dm}, "up")
    res = {}
    for be, npr in (("numpy", 1), ("numba", 1), ("numba", NPROC)):
        lat.backend, lat.nproc = be, npr
        lat.green_sum(mu, sig, Hmf, nf)                       # warm-up (JIT compile / cache load)
        t = time.time(); out = lat.green_sum(mu, sig, Hmf, nf); dt = time.time() - t
        res[(be, npr)] = (out, dt)
    ref = res[("numpy", 1)][0]
    line = []
    for key in (("numba", 1), ("numba", NPROC)):
        o = res[key][0]
        e = {k: np.abs(o[k] - ref[k]).max() / np.abs(ref[k]).max() for k in ("dm", "Gloc", "Gf")}
        e["nu"] = abs(o["nu"] - ref["nu"]); e["nf"] = abs(o["nf"] - ref["nf"])
        good = max(e["dm"], e["Gloc"], e["Gf"]) < 1e-10 and e["nu"] < 1e-12 and e["nf"] < 1e-12
        ok &= good
        line.append(f"{key[0]}x{key[1]}: " + " ".join(f"{k} {v:.1e}" for k, v in e.items()) + (" OK" if good else " FAIL"))
    t0, t1, tp = res[("numpy", 1)][1], res[("numba", 1)][1], res[("numba", NPROC)][1]
    print(f"{path} (nk={len(ks)}): numpy {t0:.2f}s | numba 1 thr {t1:.3f}s (x{t0/t1:.1f}) | "
          f"numba {NPROC} thr {tp:.3f}s (x{t0/tp:.1f})")
    for l in line:
        print("   ", l)
print("CHECK 2 OK" if ok else "CHECK 2 FAILED")
