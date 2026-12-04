"""Check 6: a^At / Sigma^At near a full or empty atomic shell (ipt.a_over_sigma_atomic).

At |nu| -> 4 the lattice mu exceeds U (N-1)/2 and the atomic problem of Eq. (S5.13) fills completely; a^At and
Sigma^At then both vanish and the plain double-precision ratio is 0/0 (this crashed the nu = 3.9, 4.0 runs).
Reference: the same formulas evaluated with mpmath arithmetic whose precision exceeds the minority occupation (up to ~1000 digits).
Pass: relative error of a^At / Sigma^At below 1e-6 for mu in [-260, 260] meV, 1 meV steps across both saturation edges (both branches),
at T = 5, 11.6, 20 K. Run: uv run --with mpmath python checks/check6_atomic_sat.py"""
import sys
from pathlib import Path
import numpy as np
import mpmath as mp
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ipt import a_over_sigma_atomic, SAT, atomic
from thf import U, NF, KB

N, n0 = NF, 0.8
z = np.linspace(-150, 150, 61) + 0.25j


def ref(zz, mu, beta):
    """Precision is raised until it covers the minority occupation h, so the cancellation in Sigma^At is resolved."""
    mp.mp.dps = 50
    m = range(N + 1)
    E = [mp.mpf(U) / 2 * (k - mp.mpf(N) / 2) ** 2 - mp.mpf(mu) * (k - mp.mpf(N) / 2) for k in m]
    lw = [mp.log(mp.binomial(N, k)) - beta * E[k] for k in m]
    mx = max(lw); p = [mp.e ** (x - mx) for x in lw]; s = sum(p); p = [x / s for x in p]
    h = min(sum(k * p[k] for k in m), sum((N - k) * p[k] for k in m)) / N
    mp.mp.dps = 40 + int(-mp.log10(h))
    E = [mp.mpf(U) / 2 * (k - mp.mpf(N) / 2) ** 2 - mp.mpf(mu) * (k - mp.mpf(N) / 2) for k in m]
    lw = [mp.log(mp.binomial(N, k)) - beta * E[k] for k in m]
    mx = max(lw); p = [mp.e ** (x - mx) for x in lw]; s = sum(p); p = [x / s for x in p]
    n = sum(k * p[k] for k in m) / N
    nn = (sum(k * k * p[k] for k in m) - N * n) / (N * (N - 1))
    a = (n + (N - 2) * nn - (N - 1) * n ** 2) / (mp.mpf(n0) * (1 - mp.mpf(n0)))
    out = []
    for x in zz:
        zc = mp.mpc(x.real, x.imag)
        G = sum(((N - k) * p[k] + (k + 1) * p[k + 1]) / N / (zc - (U * (k - mp.mpf(N) / 2) + mp.mpf(U) / 2 - mu))
                for k in range(N))
        sig = zc + mu - U * (n - mp.mpf(1) / 2) * (N - 1) - 1 / G
        out.append(complex(a / sig))
    return np.array(out)


worst, ok = 0.0, True
for T in (5.0, 11.6, 20.0):
    beta = 1 / (KB * T)
    for mu in np.r_[np.linspace(-260, 260, 53), np.arange(180, 262, 1.0), -np.arange(180, 262, 1.0)]:
        got = a_over_sigma_atomic(z, mu, beta, U, N, n0)
        r = ref(z, mu, mp.mpf(1) / (mp.mpf(KB) * mp.mpf(T)))
        err = np.max(np.abs(got - r) / np.abs(r))
        at = atomic(mu, beta, U, N)
        sat = min(at['n'], 1 - at['n']) < SAT
        worst = max(worst, err)
        if not np.isfinite(err) or err > 1e-6:
            ok = False
            print(f"FAIL T {T} mu {mu:+.0f} saturated {sat} rel.err {err:.1e}")
print(f"max rel. error {worst:.1e}; U(N-1)/2 = {U * (N - 1) / 2:.1f} meV")
print("PASS" if ok else "FAIL")
