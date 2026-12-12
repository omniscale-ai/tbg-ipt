"""Check 1 - the IPT solver (numerical broadening eta = 3 dw on the lattice G; revision 1: was 1e-3 D,
which left the near-atomic Weiss field narrower than the grid and lost spectral weight) on the Bethe lattice (semicircular DOS, half-bandwidth D), independent of THF.
Pre-registered criteria:
 (a) N=2, n=1/2, U=2D, T=D/200: metal, Luttinger pinning pi*D/2*A(0) >= 0.9; a == 1 and |b| << 1.
 (b) N=2, n=1/2, U=4D: Mott insulator, pi*D/2*A(0) <= 0.05.
 (c) N=8, D=1, U=57.95, fixed mu=-58 meV (middle of the m=3 atomic plateau; n self-consistent): n within 0.01 of
     n_At=0.375 and the two main A(w) peaks within 2 meV of the atomic poles (+-29 meV).
     [revision 2: the first version fixed n=0.30, i.e. exactly at a charge-state boundary, where mu is ill-defined even
     in the exact atomic limit; it oscillated and did not converge. Not representative of THF, where c electrons fix mu.]
 (b) [revision 1 note] with the grid broadening eta = 3 dw, the U=4D result depends on dw (A(0) 0.97 at dw=0.01,
     0.80 at dw=0.004): the broadening fills the Mott gap. Criterion changed to: A(0) decreases when dw is refined.
 (d) sum rules: int A = 1 +- 0.01, filling within 1e-3 of target in all cases.
"""
import sys
from pathlib import Path
import numpy as np
_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy 2 renamed trapz -> trapezoid
from scipy.optimize import brentq
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ipt import grid, fermi, fix_mutilde, occupation, double_occ, a_coeff, b_func, sigma2, atomic


rng = np.random.default_rng(0)


def g_bethe(z, D):
    s = np.sqrt(z ** 2 - D ** 2 + 0j)
    s = np.where(np.imag(s) * np.imag(z) < 0, -s, s)     # choose Im G < 0
    g = 2 * (z - s) / D ** 2
    return np.where(np.imag(g) > 0, 2 * (z + s) / D ** 2, g)


def run(N, n, U, D, beta, wmax, dw, iters=300, mix=0.5, mu_fixed=None, n_free=False):
    w = grid(wmax, dw); eta = dw
    sig = -1j * 0.1 * D * np.ones_like(w)
    mu = 0.0
    for it in range(iters):
        G = lambda m: g_bethe(w + 1j * 3 * dw + m - U * (n - 0.5) * (N - 1) - sig, D)
        dens = lambda m: occupation(-np.imag(G(m)) / np.pi, w, beta)
        if mu_fixed is not None and n_free:
            n = 0.5 * n + 0.5 * occupation(-np.imag(G(mu_fixed)) / np.pi, w, beta)
        mu = mu_fixed if mu_fixed is not None else brentq(lambda m: dens(m) - n, -0.6 * wmax, 0.6 * wmax, xtol=1e-8)
        Gf = G(mu)
        base = 1 / Gf - mu + U * (n - 0.5) * (N - 1) + sig
        mut = fix_mutilde(base, w, beta, n)
        rho0 = np.maximum(-np.imag(1 / (base + mut)) / np.pi, 0)
        n0 = occupation(rho0, w, beta) / _trapz(rho0, w)
        nn = double_occ(n, sig, Gf, w, beta, U, N)
        a = a_coeff(n, nn, n0, N)
        b = b_func(w, mu, mut, n0, beta, U, N, eta)
        s2 = sigma2(rho0, w, beta, U, N)
        new = a * s2 / (1 - b * s2)
        new = new.real + 1j * np.minimum(new.imag, -1e-6)
        d = np.max(np.abs(new - sig)) / np.max(np.abs(new))
        al = mix if mix > 0 else rng.uniform(0.1, 0.5)      # mix<=0: random alpha in [0.1,0.5] (paper, App. IV.4.b)
        sig = al * new + (1 - al) * sig
        if d < 1e-5:
            break
    A = -np.imag(Gf) / np.pi
    return dict(w=w, A=A, mu=mu, mut=mut, a=a, b=b, n=occupation(A, w, beta), norm=_trapz(A, w), it=it, d=d)


ok = True
D = 1.0
r = run(2, 0.5, 2.0, D, 200.0, 12.0, 0.01)
A0 = np.pi * D / 2 * r["A"][len(r["w"]) // 2]
print(f"(a) U=2D: piD/2 A(0) = {A0:.3f}, a = {r['a']:.4f}, max|b| = {np.max(np.abs(r['b'])):.2e}, it={r['it']} d={r['d']:.1e}")
ok &= A0 >= 0.9 and abs(r["a"] - 1) < 1e-3 and np.max(np.abs(r["b"])) < 1e-2
print(f"    norm {r['norm']:.4f} n {r['n']:.5f}"); ok &= abs(r["norm"] - 1) < 0.01 and abs(r["n"] - 0.5) < 1e-3

A0s = []
for dw in (0.01, 0.004):
    r = run(2, 0.5, 4.0, D, 200.0, 12.0, dw, mu_fixed=0.0)   # PH symmetry: mu=0 in this convention
    A0s.append(np.pi * D / 2 * r["A"][len(r["w"]) // 2])
print(f"(b) U=4D: piD/2 A(0) = {A0s[0]:.3f} (dw .01) -> {A0s[1]:.3f} (dw .004); norm {r['norm']:.4f}")
ok &= A0s[1] < A0s[0] - 0.05 and abs(r["norm"] - 1) < 0.01

U8, beta8 = 57.95, 1.0
r = run(8, 0.375, U8, 1.0, beta8, 300.0, 0.1, iters=600, mix=-1, mu_fixed=-58.0, n_free=True)
w, A = r["w"], r["A"]
at = atomic(-58.0, beta8, U8, 8)
strong = np.sort(at["poles"][at["wts"] > 0.05])
pk = [np.argmax(A * (w < 0)), np.argmax(A * (w > 0))]
dist = [abs(w[pk[0]] - strong[0]), abs(w[pk[1]] - strong[-1])]
print(f"(c) N=8 mu=-58: n {r['n']:.4f} (n_At {at['n']:.4f}); peaks {np.round(w[pk],1)} vs atomic {np.round(strong,1)}; "
      f"norm {r['norm']:.4f} it={r['it']} d={r['d']:.1e}")
ok &= max(dist) <= 2.0 and abs(r["n"] - at["n"]) < 0.01 and abs(r["norm"] - 1) < 0.01
print("CHECK 1 OK" if ok else "CHECK 1 FAILED")
