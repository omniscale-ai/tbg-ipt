"""Check 0 - real-axis second-order self-energy (FFT triple convolution + KK) vs an independent
imaginary-time evaluation Sigma(tau) = U^2 (N-1) G0(tau)^2 G0(beta-tau), transformed to Matsubara.
Pre-registered: relative max deviation over the first 50 Matsubara frequencies < 2%, for a PH-symmetric and an
asymmetric rho0."""
import sys
from pathlib import Path
import numpy as np
_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy 2 renamed trapz -> trapezoid
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ipt import grid, fermi, sigma2

beta, U, N = 20.0, 2.0, 2
w = grid(12.0, 0.005)
ok = True
for name, rho in (("semicircle", np.where(np.abs(w) < 1, 2 / np.pi * np.sqrt(np.clip(1 - w ** 2, 0, None)), 0)),
                  ("shifted+asym", np.where(np.abs(w - 0.4) < 1, 2 / np.pi * np.sqrt(np.clip(1 - (w - 0.4) ** 2, 0, None)) * (1 + 0.5 * (w - 0.4)), 0))):
    rho = rho / _trapz(rho, w)
    S = sigma2(rho, w, beta, U, N)
    tau = np.linspace(0, beta, 4001)
    # G0(tau) = - int rho(e) e^{-e tau} (1 - f(e)) de   (0 < tau < beta)
    f = fermi(w, beta)
    G0 = -np.array([_trapz(rho * np.exp(-w * t) * (1 - f), w) for t in tau])
    Stau = U ** 2 * (N - 1) * G0 ** 2 * G0[::-1]          # G0(beta - tau) = G0[::-1]
    wn = (2 * np.arange(50) + 1) * np.pi / beta
    S_iw_tau = np.array([_trapz(Stau * np.exp(1j * x * tau), tau) for x in wn])
    S_iw_re = np.array([_trapz(-S.imag / np.pi / (1j * x - w), w) for x in wn])
    dev = np.max(np.abs(S_iw_re - S_iw_tau)) / np.max(np.abs(S_iw_tau))
    print(f"{name:13}: Sigma(i w0) tau {S_iw_tau[0]:.4f}  real-axis {S_iw_re[0]:.4f}  max rel dev {dev:.3%}")
    ok &= dev < 0.02
print("CHECK 0 OK" if ok else "CHECK 0 FAILED")
