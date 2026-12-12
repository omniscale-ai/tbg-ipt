"""Real-axis modified IPT for an N-flavour U(N)-symmetric impurity, following
Calugaru et al., arXiv:2509.18256, Appendix IV.4 / V (Eqs. S4.68-S4.80, S5.11-S5.18).

Conventions: energies in meV, beta in 1/meV, uniform symmetric grid w = (-M..M)*dw.
Spectral functions rho(w) = -Im G(w+i0)/pi.
"""
import numpy as np
_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy 2 renamed trapz -> trapezoid
from math import comb
from scipy.signal import fftconvolve, hilbert
from scipy.optimize import brentq


def grid(wmax, dw):
    M = int(round(wmax / dw))
    return np.arange(-M, M + 1) * dw


def fermi(w, beta):
    return 0.5 * (1.0 - np.tanh(0.5 * beta * w))


def kk_real(im, pad=2):
    """Real part of a retarded function from its imaginary part (Kramers-Kronig): Re F = -H[Im F]."""
    n = len(im)
    x = np.concatenate([np.zeros(pad * n), im, np.zeros(pad * n)])
    return -np.imag(hilbert(x))[pad * n: pad * n + n]


def occupation(rho, w, beta):
    return _trapz(rho * fermi(w, beta), w)


def sigma2(rho0, w, beta, U, N):
    """Second-order self-energy, Eq. (S4.70):
    Im S(w) = -pi U^2 (N-1) [ (rho+ * rho+ * rho-~)(w) + (rho- * rho- * rho+~)(w) ],
    rho+ = rho0 f, rho- = rho0 (1-f), ~ = reflected. Real part by KK over the full 3x support."""
    dw = w[1] - w[0]
    M = (len(w) - 1) // 2
    f = fermi(w, beta)
    rp, rm = rho0 * f, rho0 * (1 - f)
    c = fftconvolve(fftconvolve(rp, rp), rm[::-1]) + fftconvolve(fftconvolve(rm, rm), rp[::-1])
    im_full = -np.pi * U ** 2 * (N - 1) * dw ** 2 * c          # grid from -3M dw .. 3M dw
    im_full = np.minimum(im_full, 0.0)
    re_full = kk_real(im_full)
    s = slice(2 * M, 4 * M + 1)
    return re_full[s] + 1j * im_full[s]


# ---------------------------------------------------------------- atomic limit (Appendix V.1)
def atomic(mu, beta, U, N):
    """p_m, n_At, <nn>_At and pole data of G_At (Eq. S5.13). E_m = U/2 (m-N/2)^2 - mu (m-N/2)."""
    m = np.arange(N + 1)
    E = 0.5 * U * (m - N / 2) ** 2 - mu * (m - N / 2)
    lw = np.log([comb(N, int(k)) for k in m]) - beta * E
    p = np.exp(lw - lw.max()); p /= p.sum()
    n = (m * p).sum() / N
    nn = ((m ** 2 * p).sum() - N * n) / (N * (N - 1))
    mm = m[:-1]
    wts = ((N - mm) * p[:-1] + (mm + 1) * p[1:]) / N
    poles = U * (mm - N / 2) + U / 2 - mu            # G_At(z) = sum wts / (z - poles)
    return dict(p=p, n=n, nn=nn, wts=wts, poles=poles)


def sigma_atomic(z, mu, beta, U, N):
    at = atomic(mu, beta, U, N)
    G = (at['wts'][None, :] / (z[:, None] - at['poles'][None, :])).sum(1)
    return z + mu - U * (at['n'] - 0.5) * (N - 1) - 1.0 / G, at


# ---------------------------------------------------------------- interpolation (Eqs. S4.71-S4.80)
def a_coeff(n, nn, n0, N):
    return (n + (N - 2) * nn - (N - 1) * n ** 2) / (n0 * (1 - n0))


SAT = 1e-9   # atomic shell counts as full (empty) when 1 - n_At (n_At) is below this


def a_over_sigma_atomic(z, mu, beta, U, N, n0):
    """a^At / Sigma^At(z) of Eq. (S4.79). Near a full (empty) atomic shell, which happens at |nu| -> 4 where the
    lattice mu exceeds U (N-1)/2, both vanish like the minority occupation h and the direct ratio is 0/0 in
    double precision. Their ratio has a finite limit: with h = 1 - n_At (or n_At), a^At ~ h / (n0 (1 - n0)) and
    Sigma^At ~ (N-1) U^2 h / (z - P), P the next pole inward, so a^At / Sigma^At -> (z - P) / (U^2 (N-1) n0 (1 - n0)).
    checks/check6_atomic_sat.py compares both branches with a high-precision evaluation."""
    at = atomic(mu, beta, U, N)
    m = np.arange(N + 1)
    holes = ((N - m) * at['p']).sum() / N          # 1 - n_At without cancellation
    if min(holes, at['n']) < SAT:
        k = N - 2 if holes < at['n'] else 1        # transition m=k -> k+1 next to the saturated one
        P = U * (k - N / 2) + U / 2 - mu
        return (z - P) / (U ** 2 * (N - 1) * n0 * (1 - n0))
    sAt, _ = sigma_atomic(z, mu, beta, U, N)
    return a_coeff(at['n'], at['nn'], n0, N) / sAt


def b_func(w, mu, mut, n0, beta, U, N, eta):
    z = w + 1j * eta
    s2At = U ** 2 * (N - 1) * n0 * (1 - n0) / (z + mut)
    return 1.0 / s2At - a_over_sigma_atomic(z, mu, beta, U, N, n0)


def double_occ(n, sig, G, w, beta, U, N):
    """<nn>_ss from Eq. (S4.74)."""
    return n ** 2 - _trapz(np.imag(sig * G) * fermi(w, beta), w) / (np.pi * U * (N - 1))


def fix_mutilde(Ginv_shifted, w, beta, n):
    """Find mu~ such that n0(mu~) = n, with G0^{mu~}(w) = 1/(Ginv_shifted(w) + mu~).
    Bracket searched on a scan inside the frequency window (the shifted spectrum must stay on the grid)."""
    def n0(mt):
        rho = np.maximum(-np.imag(1.0 / (Ginv_shifted + mt)) / np.pi, 0.0)
        return occupation(rho, w, beta) / max(_trapz(rho, w), 1e-12)
    xs = np.linspace(-0.8 * w[-1], 0.8 * w[-1], 161)
    vs = np.array([n0(x) - n for x in xs])
    i = np.where(np.sign(vs[:-1]) != np.sign(vs[1:]))[0]
    if len(i) == 0:
        raise ValueError(f"mu~ not bracketed: n0 range [{vs.min()+n:.3f},{vs.max()+n:.3f}] target {n:.3f}")
    j = i[np.argmin(np.abs(xs[i]))]
    return brentq(lambda mt: n0(mt) - n, xs[j], xs[j + 1], xtol=1e-7)


def ipt_step(Gf, sig_int, mu, n, w, beta, U, N, eta, nn=None):
    """One IPT impurity update (steps 4a-6 of App. IV.4.b). Gf: local f Green's function (retarded, per flavour),
    sig_int: current dynamical f self-energy. Returns new interpolated self-energy and diagnostics."""
    # 4a: G0^{mu~} = 1 / (1/Gf - mu + mu~ + U (n-1/2)(N-1) + Sigma_int)
    base = 1.0 / Gf - mu + U * (n - 0.5) * (N - 1) + sig_int
    mut = fix_mutilde(base, w, beta, n)
    G0t = 1.0 / (base + mut)
    rho0 = -np.imag(G0t) / np.pi
    rho0 = np.maximum(rho0, 0.0)
    n0 = occupation(rho0, w, beta) / _trapz(rho0, w)
    # 4b: double occupancy
    if nn is None:
        nn = double_occ(n, sig_int, Gf, w, beta, U, N)
    # 4c: a, b
    a = a_coeff(n, nn, n0, N)
    b = b_func(w, mu, mut, n0, beta, U, N, eta)
    # 5-6
    s2 = sigma2(rho0, w, beta, U, N)
    s_int = a * s2 / (1.0 - b * s2)
    # enforce causality (Im <= 0) against discretisation noise
    s_int = s_int.real + 1j * np.minimum(s_int.imag, -1e-6)
    return s_int, dict(mut=mut, n0=n0, nn=nn, a=a)


def lorentz_smooth(sig, w, eta):
    """Evaluate a retarded function at w + i*eta from its real-axis values: Im part convolved with a Lorentzian of
    half-width eta, Re part rebuilt by KK. Regularises near-real-axis poles of the interpolated IPT self-energy
    (they otherwise wander on the grid and prevent convergence)."""
    if eta <= 0:
        return sig
    dw = w[1] - w[0]
    x = np.arange(-len(w) + 1, len(w)) * dw
    L = eta / np.pi / (x ** 2 + eta ** 2) * dw
    im = fftconvolve(sig.imag, L, mode="same")
    im = np.minimum(im, -1e-6)
    return kk_real(im) + 1j * im
