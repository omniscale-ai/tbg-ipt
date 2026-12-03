"""Check 4 - the generic Wick decoupler (src/hf_local.py) reproduces Gautam's hand-written W and J mean-field terms.
Pre-registered: on converged density matrices (nu = 0, 1, 3, -2) the W part and the J part of thf.mean_field_terms
agree with d e/d rho from (S1.15) and (S1.16) to 1e-10; h is Hermitian. A random spin-symmetric rho is also tested
(Gautam's code may assume symmetric-phase structure, so a mismatch there is reported, not failed)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import thf
from hf_local import h_mf

def gautam_part(dm, which):
    d = {"up": dm, "down": dm}
    full = thf.mean_field_terms(d, "up", ())
    saved = (thf.W1, thf.W3, thf.J)
    if which == "W": thf.W1, thf.W3 = 0.0, 0.0
    if which == "J": thf.J = 0.0
    off = thf.mean_field_terms(d, "up", ())
    thf.W1, thf.W3, thf.J = saved
    return full - off

ok = True
dms = {nu: np.load(f"runs/d01_pos/nu_{nu:+.2f}.npz")["dm"] for nu in (0.0, 1.0, 3.0)}
dms[-2.0] = np.load("runs/d01_neg/nu_-2.00.npz")["dm"]
rng = np.random.default_rng(0)
A = rng.normal(size=(12, 12)) + 1j * rng.normal(size=(12, 12)); Hr = A + A.conj().T
ev, vec = np.linalg.eigh(Hr); dm_rand = (vec * rng.uniform(0, 1, 12)) @ vec.conj().T
dms["random"] = dm_rand.T
for key, dm in dms.items():
    for which, coup in (("W", (thf.W1, thf.W3)), ("J", thf.J)):
        g = gautam_part(dm, which); w = h_mf(which, coup, dm)
        dev = np.abs(g - w).max(); herm = np.abs(w - w.conj().T).max()
        good = dev < 1e-10 and herm < 1e-10
        if key != "random": ok &= good
        print(f"  nu {key!s:>6} {which}: max|Gautam - Wick| = {dev:.1e} (scale {np.abs(g).max():.1f} meV), "
              f"Hermitian dev {herm:.0e} {'OK' if good else ('MISMATCH' if key != 'random' else 'differs')}")
print("CHECK 4 OK" if ok else "CHECK 4 FAILED")
