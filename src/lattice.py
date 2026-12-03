"""THF lattice Green's function on the real axis (Eq. S4.81) and its k-sums (k-parallel via fork Pool)."""
import os
import multiprocessing as mp
import numpy as np
from thf import NF, U

_L = None    # lattice object inherited by forked workers


def _work(args):
    ks_idx, mu, sig, hstat, hk_extra = args
    return _L._partial(ks_idx, mu, sig, hstat, hk_extra)


class Lattice:
    def __init__(self, ks, weights, H0, w, beta, gamma_c=1.0, chunk=200):
        self.ks, self.wk = ks, weights / weights.sum()
        self.H0k = np.array([H0(*k) for k in ks])          # (Nk,12,12)
        self.w, self.beta, self.gc, self.chunk = w, beta, gamma_c, chunk
        self.f = 0.5 * (1 - np.tanh(0.5 * beta * w))
        self.dw = w[1] - w[0]
        self.nproc = int(os.environ.get("IPT_NPROC", min(16, os.cpu_count() or 1)))
        self.pool = None
        self.backend = os.environ.get("IPT_BACKEND", "numba")   # "numba" (block inversion) or "numpy" (reference)

    def _partial(self, ks_idx, mu, sig, hstat, hk_extra=None):
        w, nw = self.w, len(self.w)
        dm = np.zeros((12, 12), complex)
        Gloc = np.zeros((nw, 12), complex)
        for ik in ks_idx:
            Hk = self.H0k[ik] + hstat + (0 if hk_extra is None else hk_extra[ik])
            for s in range(0, nw, self.chunk):
                e = slice(s, min(s + self.chunk, nw))
                Z = (w[e] + mu)[:, None, None] * np.eye(12)[None] - Hk[None] - sig[e][:, :, None] * np.eye(12)[None]
                G = np.linalg.inv(Z)
                Gloc[e] += self.wk[ik] * np.einsum("wii->wi", G)
                A = (G - np.conj(np.transpose(G, (0, 2, 1)))) / (-2j * np.pi)
                dm += self.wk[ik] * np.tensordot(self.f[e] * self.dw, A, axes=(0, 0))
        return dm, Gloc

    def green_sum(self, mu, sig_f, Hmf, n, want=("dm", "Gf", "Aorb"), k_index=None, full_c=True, hk_extra=None):
        """Sum over k of G(w,k) = [(w+mu) - H0(k) - Hmf - U(N-1) n P_f - Sigma(w)]^{-1}.
        Sigma = -i Gamma_c on c (8 orbitals), sig_f (dynamical f self-energy) on f.
        Note Hmf (Gautam's mean_field_terms) already contains -U(N-1)/2 on f.
        hk_extra: optional (Nk,12,12) k-dependent static term (e.g. the Fock part of H_V), added to H(k).
        The numba backend also returns "dmk", the per-k density matrix (code convention, = rho(k)^T)."""
        w, nw = self.w, len(self.w)
        sig = np.zeros((nw, 12), complex)
        sig[:, :8] = -1j * self.gc
        sig[:, 8:] = sig_f[:, None]
        hstat = Hmf.copy()
        hstat[8:, 8:] += U * (NF - 1) * n * np.eye(4)
        if k_index is None and self.backend == "numba":
            import numba
            from ksum_nb import ksum
            numba.set_num_threads(min(self.nproc, numba.config.NUMBA_NUM_THREADS))
            Hk = self.H0k + hstat[None]
            if hk_extra is not None:
                Hk = Hk + hk_extra
            Hk = np.ascontiguousarray(Hk)
            dm, Gloc, dmk = ksum(Hk, self.wk, w, float(mu), float(self.gc), np.ascontiguousarray(sig_f, complex),
                                 self.f * self.dw, numba.get_num_threads(), bool(full_c))
            out = self._finish(dm, Gloc, w)
            dmk[:, :8, :8] += np.eye(8)[None] * self.gc / (np.pi * (-w[0]))   # same c tail as the local dm
            out["dmk"] = 0.5 * (dmk + np.conj(np.transpose(dmk, (0, 2, 1))))
            return out
        if k_index is None and self.nproc > 1:
            global _L
            if self.pool is None:
                _L = self
                self.pool = mp.get_context("fork").Pool(self.nproc)
            parts = np.array_split(np.arange(len(self.ks)), self.nproc)
            res = self.pool.map(_work, [(p, mu, sig, hstat, hk_extra) for p in parts])
            dm = sum(r[0] for r in res); Gloc = sum(r[1] for r in res)
            return self._finish(dm, Gloc, w)
        dm = np.zeros((12, 12), complex)
        Gloc = np.zeros((nw, 12), complex)
        idx = range(len(self.ks)) if k_index is None else k_index
        out_k = []
        for ik in idx:
            Hk = self.H0k[ik] + hstat + (0 if hk_extra is None else hk_extra[ik])
            for s in range(0, nw, self.chunk):
                e = slice(s, min(s + self.chunk, nw))
                Z = (w[e] + mu)[:, None, None] * np.eye(12)[None] - Hk[None] - sig[e][:, :, None] * np.eye(12)[None]
                G = np.linalg.inv(Z)
                if k_index is not None:
                    out_k.append((ik, e, np.einsum("wii->wi", G)))
                    continue
                Gloc[e] += self.wk[ik] * np.einsum("wii->wi", G)
                if "dm" in want:
                    A = (G - np.conj(np.transpose(G, (0, 2, 1)))) / (-2j * np.pi)
                    dm += self.wk[ik] * np.tensordot(self.f[e] * self.dw, A, axes=(0, 0))
        if k_index is not None:
            return out_k
        return self._finish(dm, Gloc, w)

    def _finish(self, dm, Gloc, w):
        # Lorentzian tail of the c orbitals below the window (occupied, missed by the integral)
        dm[:8, :8] += np.eye(8) * self.gc / (np.pi * (-w[0]))
        dm = 0.5 * (dm + dm.conj().T)
        Gf = Gloc[:, 8:].mean(1)
        return dict(dm=dm, Gf=Gf, Gloc=Gloc, nu=2 * (np.trace(dm).real - 6), nf=np.trace(dm[8:, 8:]).real / 4)
