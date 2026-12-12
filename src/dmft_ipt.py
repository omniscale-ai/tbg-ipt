"""Symmetric-phase DMFT + Hartree-Fock for the THF model with the real-axis modified-IPT solver
(Calugaru et al., arXiv:2509.18256, App. IV.4.b, Fig. S11). Fixed total filling nu; spin/flavour symmetric.

python src/dmft_ipt.py NU --T 11.6 --sample_len 6 --out runs/x.npz [--seed runs/prev.npz]
"""
import sys, time, argparse
from pathlib import Path
import numpy as np
_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy 2 renamed trapz -> trapezoid
sys.path.insert(0, str(Path(__file__).parent))
from thf import SBhamiltonian, sample_BZ_direct, mean_field_terms, symmetric_dm, U, U2, NF, KB, TERMS, vq_matrix, fock_V
import thf
from ipt import grid
from lattice import Lattice


rng = np.random.default_rng(1)


def find_mu(lat, target, sig, Hmf, n, mu0, tol=1e-4, full_c=False, hk_extra=None):
    f = lambda m: lat.green_sum(m, sig, Hmf, n, full_c=full_c, hk_extra=hk_extra)   # c diagonal of Gloc only when needed
    x0, r0 = mu0, f(mu0)
    if abs(r0["nu"] - target) < tol:
        return x0, r0
    x1 = x0 + (2.0 if r0["nu"] < target else -2.0)
    r1 = f(x1)
    for _ in range(30):
        d = r1["nu"] - r0["nu"]
        x2 = x1 + (target - r1["nu"]) * (x1 - x0) / d if abs(d) > 1e-9 else x1 + 1.0
        x2 = np.clip(x2, x1 - 30, x1 + 30)
        x0, r0, x1, r1 = x1, r1, x2, f(x2)
        if abs(r1["nu"] - target) < tol:
            break
    return x1, r1


def solve(nu, T=11.6, sample_len=6, wmax=300.0, dw=0.25, gamma_c=1.0, mix=0.3, maxit=60, tol_sig=5e-3,
          tol_dm=5e-4, seed=None, eta=None, verbose=True, amix=(0.05, 0.2), eta_s=0.0, rng_seed=None):
    beta = 1.0 / (KB * T)
    gen = rng if rng_seed is None else np.random.default_rng(rng_seed)   # own stream for a retry
    w = grid(wmax, dw)
    eta = dw if eta is None else eta
    ks, wts = sample_BZ_direct(sample_len)
    lat = Lattice(ks, wts, SBhamiltonian(), w, beta, gamma_c)
    use_vf = "vf" in TERMS                      # k-dependent Fock part of H_V needs the per-k density matrix
    Vkk = vq_matrix(ks) if use_vf else None
    dmk = None
    if seed is not None:
        s = np.load(seed)
        assert np.allclose(s["w"], w), "seed grid mismatch"
        dm, sig, mu = s["dm"], s["sig"], float(s["mu"])
        nf = float(np.trace(dm[8:, 8:]).real / 4)
        if use_vf and "dmk" in s.files and s["dmk"].shape[0] == len(ks):
            dmk = s["dmk"]
    else:
        dm = symmetric_dm(nu)["up"]
        sig = -1j * gamma_c * np.ones_like(w, dtype=complex)
        mu, nf = 0.0, 0.5 + nu / 8
    hist = []
    t0 = time.time()
    hF = None
    for it in range(1, maxit + 1):
        Hmf = mean_field_terms({"up": dm, "down": dm}, "up")
        if use_vf:
            if dmk is None:                       # no per-k seed: one lattice pass without the Fock term
                dmk = lat.green_sum(mu, sig, Hmf, nf, full_c=False)["dmk"]
            hF = fock_V(Vkk, lat.wk, dmk)
        mu, res = find_mu(lat, nu, sig, Hmf, nf, mu, hk_extra=hF)
        n_new = res["nf"]
        dm_new = res["dm"].copy()
        dm_new[8:, 8:] = n_new * np.eye(4)          # Eq. (S4.86): f block diagonal
        # Weiss field uses the Hartree shift consistent with the lattice G (old nf); target filling n_new
        sig_new, diag = _ipt_consistent(res["Gf"], sig, mu, nf, n_new, w, beta, eta, eta_s)
        dsig = np.max(np.abs(sig_new - sig)) / max(np.max(np.abs(sig_new)), 1e-9)
        ddm = np.max(np.abs(dm_new - dm))
        if use_vf:
            ddm = max(ddm, np.max(np.abs(res["dmk"] - dmk)))
        al = mix if mix > 0 else gen.uniform(*amix)   # mix<=0: random alpha (paper: [0.1,0.5], App. IV.4.b)
        sig = al * sig_new + (1 - al) * sig
        dm = al * dm_new + (1 - al) * dm
        if use_vf:
            dmk = al * res["dmk"] + (1 - al) * dmk
        nf = float(np.trace(dm[8:, 8:]).real / 4)
        hist.append((it, mu, diag["mut"], n_new, diag["n0"], diag["nn"], diag["a"], dsig, ddm, res["nu"]))
        if verbose:
            print(f"it {it:3d} mu {mu:8.3f} mu~ {diag['mut']:8.3f} nf {n_new:.4f} n0 {diag['n0']:.4f} "
                  f"<nn> {diag['nn']:.4f} a {diag['a']:.3f} dSig {dsig:.2e} dDM {ddm:.2e} nu {res['nu']:.4f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)
        if it > 3 and dsig < tol_sig and ddm < tol_dm:
            break
    # final lattice pass for observables
    Hmf = mean_field_terms({"up": dm, "down": dm}, "up")
    hF = fock_V(Vkk, lat.wk, dmk) if use_vf else None
    mu, res = find_mu(lat, nu, sig, Hmf, nf, mu, full_c=True, hk_extra=hF)
    extra = dict(dmk=dmk, hF_max=float(np.abs(hF).max())) if use_vf else {}
    return dict(**extra,w=w, sig=sig, dm=dm, mu=mu, nf=nf, nu=res["nu"], Gloc=res["Gloc"], Gf=res["Gf"],
                eta=eta, eta_s=eta_s, amix=np.array(amix), terms=np.array(sorted(TERMS), dtype=str), U=U, U2=U2, T=T,
                params_file=thf.PARAMS_FILE, params_json=thf.PARAMS_JSON, theta=thf.THETA, W1=thf.W1, W3=thf.W3,
                V=thf.V, J=thf.J, beta=beta, sample_len=sample_len, gamma_c=gamma_c, hist=np.array(hist),
                converged=bool(hist[-1][7] < tol_sig and hist[-1][8] < tol_dm))


def _ipt_consistent(Gf, sig, mu, n_weiss, n_target, w, beta, eta, eta_s=0.0):
    """ipt_step with separate n for the Weiss-field Hartree shift and for the target filling."""
    from ipt import fix_mutilde, occupation, double_occ, a_coeff, b_func, sigma2, lorentz_smooth
    base = 1.0 / Gf - mu + U * (n_weiss - 0.5) * (NF - 1) + sig
    mut = fix_mutilde(base, w, beta, n_target)
    rho0 = np.maximum(-np.imag(1.0 / (base + mut)) / np.pi, 0.0)
    n0 = occupation(rho0, w, beta) / _trapz(rho0, w)
    nn = double_occ(n_target, sig, Gf, w, beta, U, NF)
    a = a_coeff(n_target, nn, n0, NF)
    b = b_func(w, mu, mut, n0, beta, U, NF, eta)
    s2 = sigma2(rho0, w, beta, U, NF)
    s = a * s2 / (1.0 - b * s2)
    s = s.real + 1j * np.minimum(s.imag, -1e-6)
    if not np.all(np.isfinite(s)):
        raise FloatingPointError(f"non-finite IPT self-energy (mu {mu:.2f}, n0 {n0:.4f}, a {a:.3g})")
    return lorentz_smooth(s, w, eta_s), dict(mut=mut, n0=n0, nn=nn, a=a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("nu", type=float)
    ap.add_argument("--T", type=float, default=11.6)
    ap.add_argument("--sample_len", type=int, default=6)
    ap.add_argument("--wmax", type=float, default=300.0)
    ap.add_argument("--dw", type=float, default=0.25)
    ap.add_argument("--mix", type=float, default=-1.0)
    ap.add_argument("--maxit", type=int, default=60)
    ap.add_argument("--seed")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = solve(a.nu, a.T, a.sample_len, a.wmax, a.dw, mix=a.mix, maxit=a.maxit, seed=a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **r)
    print("saved", a.out, "converged" if r["converged"] else "NOT converged")
