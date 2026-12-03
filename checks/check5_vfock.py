"""Check 5 - Fock part of H_V (S1.14).
Pre-registered:
 (a) On a translation-invariant ring of N k-points (random symmetric V(q), random rho(k)), the generic Wick generator
     applied to (1/(2N)) sum V(q) :c+_{k1+q,i} c_{k1,i}: :c+_{k2-q,j} c_{k2,j}: gives h(k) = V(0) nu_c (Hartree)
     + fock_V (Fock with dm - 1/2) to 1e-12, and no k-off-diagonal blocks.
 (b) fock_V vanishes at dm(k) = 1/2 (CNP reference); (c) it is Hermitian.
 (d) The lattice k-sum applies a k-dependent term identically in the numba and numpy backends (dm, Gloc to 1e-10),
     and sum_k w_k dmk equals the local dm (1e-12).
 (e) Report the size of h_F on converged base-model solutions (one lattice pass)."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hf_local import energy_and_h, _no
import thf
from thf import fock_V, vq_matrix, sample_BZ_direct, SBhamiltonian, mean_field_terms
from lattice import Lattice

ok = True
def rep(name, cond, msg=""):
    global ok
    ok &= bool(cond); print(f"  {'OK  ' if cond else 'FAIL'} {name} {msg}")

# (a) ring test
rng = np.random.default_rng(7)
N, no = 5, 2
Vq = rng.uniform(0.5, 2.0, N); Vq[1:] = 0.5 * (Vq[1:] + Vq[1:][::-1])      # V(q) = V(-q)
ix = lambda k, i: no * (k % N) + i
terms = []
for k1 in range(N):
    for k2 in range(N):
        for q in range(N):
            for i in range(no):
                for j in range(no):
                    terms += _no(Vq[q] / (2 * N), (True, ix(k1 + q, i)), (False, ix(k1, i)),
                                 (True, ix(k2 - q, j)), (False, ix(k2, j)))
rho = np.zeros((N * no, N * no), complex); dmk = np.zeros((N, no, no), complex)
for k in range(N):
    A = rng.normal(size=(no, no)) + 1j * rng.normal(size=(no, no)); ev, vec = np.linalg.eigh(A + A.conj().T)
    r = (vec * rng.uniform(0, 1, no)) @ vec.conj().T
    rho[no * k:no * k + no, no * k:no * k + no] = r; dmk[k] = r.T
_, h = energy_and_h(terms, rho)
nu_c = sum(np.trace(dmk[k]).real - no / 2 for k in range(N)) / N
Vkk = np.array([[Vq[(a - b) % N] for b in range(N)] for a in range(N)])
dev, offk = 0.0, 0.0
for k in range(N):
    exp = Vq[0] * nu_c * np.eye(no) - sum(Vkk[k, kp] * (dmk[kp] - 0.5 * np.eye(no)) for kp in range(N)) / N
    dev = max(dev, np.abs(h[no * k:no * k + no, no * k:no * k + no] - exp).max())
    for kp in range(N):
        if kp != k: offk = max(offk, np.abs(h[no * k:no * k + no, no * kp:no * kp + no]).max())
rep("(a) ring: Wick = Hartree + Fock(dm - 1/2)", dev < 1e-12, f"(max dev {dev:.1e}; k-off-diagonal {offk:.1e})")

# (b), (c) on the real grid
ks, wts = sample_BZ_direct(6); wk = wts / wts.sum(); Vg = vq_matrix(ks)
half = np.tile(0.5 * np.eye(12), (len(ks), 1, 1))
rep("(b) h_F = 0 at dm = 1/2", np.abs(fock_V(Vg, wk, half)).max() == 0)
A = rng.normal(size=(len(ks), 12, 12)) + 1j * rng.normal(size=(len(ks), 12, 12)); Hr = A + np.conj(np.transpose(A, (0, 2, 1)))
hr = fock_V(Vg, wk, 0.05 * Hr + half)
rep("(c) h_F Hermitian", np.abs(hr - np.conj(np.transpose(hr, (0, 2, 1)))).max() < 1e-12)
print(f"      V(k-k')/Omega0 on the grid: {Vg.min():.1f} .. {Vg.max():.2f} meV")

# (d) lattice backends with a k-dependent term
r = np.load(ROOT / "runs/d01_pos/nu_+1.00.npz", allow_pickle=True)
w, sig, dm, mu, nf, beta = r["w"], r["sig"], r["dm"], float(r["mu"]), float(r["nf"]), float(r["beta"])
lat = Lattice(ks, wts, SBhamiltonian(()), w, beta)
Hmf = mean_field_terms({"up": dm, "down": dm}, "up", ())
extra = 0.3 * Hr / np.abs(Hr).max() * 5.0                               # random Hermitian, up to 5 meV
lat.backend, lat.nproc = "numba", 12
a = lat.green_sum(mu, sig, Hmf, nf, hk_extra=extra)
lat.backend, lat.nproc = "numpy", 1
b = lat.green_sum(mu, sig, Hmf, nf, hk_extra=extra)
e1 = max(np.abs(a[k] - b[k]).max() / np.abs(b[k]).max() for k in ("dm", "Gloc"))
rep("(d) numba == numpy with a k-dependent term", e1 < 1e-10, f"({e1:.1e})")
e2 = np.abs(np.einsum("k,kab->ab", wk, a["dmk"]) - a["dm"]).max()
rep("    sum_k w_k dmk == dm", e2 < 1e-12, f"({e2:.1e})")

# (e) size of h_F on converged base-model solutions
lat.backend, lat.nproc = "numba", 12
for nu in (0.0, 1.0, 3.0):
    r = np.load(ROOT / f"runs/d01_pos/nu_{nu:+.2f}.npz", allow_pickle=True)
    Hmf = mean_field_terms({"up": r["dm"], "down": r["dm"]}, "up", ())
    o = lat.green_sum(float(r["mu"]), r["sig"], Hmf, float(r["nf"]))
    hF = fock_V(Vg, wk, o["dmk"])
    G = np.argmin(np.linalg.norm(ks, axis=1))
    print(f"      nu {nu:.1f}: max|h_F| = {np.abs(hF).max():.2f} meV; at Gamma_M: Gamma3 diag {np.diag(hF[G])[:4].real.round(2)}, "
          f"Gamma1+2 diag {np.diag(hF[G])[4:8].real.round(2)}; spread over k of the c3 diagonal "
          f"{np.ptp(hF[:, 0, 0].real):.2f} meV")
print("CHECK 5 OK" if ok else "CHECK 5 FAILED")
