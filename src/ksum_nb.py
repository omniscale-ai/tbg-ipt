"""numba k-sum for the THF lattice Green's function with block (Schur-complement) inversion, re/im split.

G(k,w) = [Z]^-1,  Z = (w+mu) I - H(k) - diag(-i Gc * I8, sig_f(w) * I4).
The c self-energy is a constant scalar, so H_cc(k) = U diag(eps) U^+ is diagonalised once per k and
    (z_c - H_cc)^-1 = U g U^+,   g_a = 1/(z_c - eps_a),   z_c = w + mu + i Gc.
In the rotated basis T = diag(U, I4), with W = U^+ H_cf (8x4) and V = H_fc U (4x8):
    G_ff  = [z_f - H_ff - V g W]^-1               (only a 4x4 inverse per frequency)
    G^_cf = g W G_ff,   G^_fc = G_ff V g,   G^_cc = g + g (W G_ff V) g.
The density matrix is accumulated in the rotated basis and rotated back once per k.

Performance layout: every per-frequency quantity is stored as separate real and imaginary float64 arrays with the
frequency as the last (contiguous) axis, in blocks of NB frequencies, and all complex arithmetic inside the frequency
loops is written out in real operations, so that LLVM can vectorise those loops (complex128 arrays did not vectorise).
The 4x4 inverse uses the explicit cofactor formula (no pivoting branches). The c-orbital diagonal of Gloc needs a
full rotation and is only computed when full_c=True (it is not used inside the DMFT loop).
Reference implementation: Lattice backend "numpy"; equivalence is tested in checks/check2_numba.py.
"""
import numpy as np
from numba import njit, prange

NB = 128
FM = True          # fastmath: lets LLVM reassociate the frequency reductions; deviations stay at 1e-15 (check 2)


@njit(cache=True, inline="always", fastmath=FM)
def _m(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


@njit(cache=True, inline="always", fastmath=FM)
def _d2(a, b, c, d):
    """a*b - c*d for complex tuples."""
    x = _m(a, b); y = _m(c, d)
    return (x[0] - y[0], x[1] - y[1])


@njit(cache=True, inline="always", fastmath=FM)
def _t3(sgn, a, x, b, y, c, z, inv):
    """sgn * (a*x - b*y + c*z) * inv for complex tuples."""
    p = _m(a, x); q = _m(b, y); r = _m(c, z)
    s = (sgn * (p[0] - q[0] + r[0]), sgn * (p[1] - q[1] + r[1]))
    return _m(s, inv)


@njit(cache=True, fastmath=FM)
def _inv4(Sr, Si, Gr, Gi, n):
    """G[:, :, t] = inverse of S[:, :, t] (re/im split) by the cofactor formula."""
    for t in range(n):
        a00 = (Sr[0, 0, t], Si[0, 0, t]); a01 = (Sr[0, 1, t], Si[0, 1, t]); a02 = (Sr[0, 2, t], Si[0, 2, t]); a03 = (Sr[0, 3, t], Si[0, 3, t])
        a10 = (Sr[1, 0, t], Si[1, 0, t]); a11 = (Sr[1, 1, t], Si[1, 1, t]); a12 = (Sr[1, 2, t], Si[1, 2, t]); a13 = (Sr[1, 3, t], Si[1, 3, t])
        a20 = (Sr[2, 0, t], Si[2, 0, t]); a21 = (Sr[2, 1, t], Si[2, 1, t]); a22 = (Sr[2, 2, t], Si[2, 2, t]); a23 = (Sr[2, 3, t], Si[2, 3, t])
        a30 = (Sr[3, 0, t], Si[3, 0, t]); a31 = (Sr[3, 1, t], Si[3, 1, t]); a32 = (Sr[3, 2, t], Si[3, 2, t]); a33 = (Sr[3, 3, t], Si[3, 3, t])
        s0 = _d2(a00, a11, a10, a01); s1 = _d2(a00, a12, a10, a02); s2 = _d2(a00, a13, a10, a03)
        s3 = _d2(a01, a12, a11, a02); s4 = _d2(a01, a13, a11, a03); s5 = _d2(a02, a13, a12, a03)
        c5 = _d2(a22, a33, a32, a23); c4 = _d2(a21, a33, a31, a23); c3 = _d2(a21, a32, a31, a22)
        c2 = _d2(a20, a33, a30, a23); c1 = _d2(a20, a32, a30, a22); c0 = _d2(a20, a31, a30, a21)
        p0 = _m(s0, c5); p1 = _m(s1, c4); p2 = _m(s2, c3); p3 = _m(s3, c2); p4 = _m(s4, c1); p5 = _m(s5, c0)
        dr = p0[0] - p1[0] + p2[0] + p3[0] - p4[0] + p5[0]
        di = p0[1] - p1[1] + p2[1] + p3[1] - p4[1] + p5[1]
        q = 1.0 / (dr * dr + di * di)
        inv = (dr * q, -di * q)
        g = _t3(1.0, a11, c5, a12, c4, a13, c3, inv); Gr[0, 0, t] = g[0]; Gi[0, 0, t] = g[1]
        g = _t3(-1.0, a01, c5, a02, c4, a03, c3, inv); Gr[0, 1, t] = g[0]; Gi[0, 1, t] = g[1]
        g = _t3(1.0, a31, s5, a32, s4, a33, s3, inv); Gr[0, 2, t] = g[0]; Gi[0, 2, t] = g[1]
        g = _t3(-1.0, a21, s5, a22, s4, a23, s3, inv); Gr[0, 3, t] = g[0]; Gi[0, 3, t] = g[1]
        g = _t3(-1.0, a10, c5, a12, c2, a13, c1, inv); Gr[1, 0, t] = g[0]; Gi[1, 0, t] = g[1]
        g = _t3(1.0, a00, c5, a02, c2, a03, c1, inv); Gr[1, 1, t] = g[0]; Gi[1, 1, t] = g[1]
        g = _t3(-1.0, a30, s5, a32, s2, a33, s1, inv); Gr[1, 2, t] = g[0]; Gi[1, 2, t] = g[1]
        g = _t3(1.0, a20, s5, a22, s2, a23, s1, inv); Gr[1, 3, t] = g[0]; Gi[1, 3, t] = g[1]
        g = _t3(1.0, a10, c4, a11, c2, a13, c0, inv); Gr[2, 0, t] = g[0]; Gi[2, 0, t] = g[1]
        g = _t3(-1.0, a00, c4, a01, c2, a03, c0, inv); Gr[2, 1, t] = g[0]; Gi[2, 1, t] = g[1]
        g = _t3(1.0, a30, s4, a31, s2, a33, s0, inv); Gr[2, 2, t] = g[0]; Gi[2, 2, t] = g[1]
        g = _t3(-1.0, a20, s4, a21, s2, a23, s0, inv); Gr[2, 3, t] = g[0]; Gi[2, 3, t] = g[1]
        g = _t3(-1.0, a10, c3, a11, c1, a12, c0, inv); Gr[3, 0, t] = g[0]; Gi[3, 0, t] = g[1]
        g = _t3(1.0, a00, c3, a01, c1, a02, c0, inv); Gr[3, 1, t] = g[0]; Gi[3, 1, t] = g[1]
        g = _t3(-1.0, a30, s3, a31, s1, a32, s0, inv); Gr[3, 2, t] = g[0]; Gi[3, 2, t] = g[1]
        g = _t3(1.0, a20, s3, a21, s1, a22, s0, inv); Gr[3, 3, t] = g[0]; Gi[3, 3, t] = g[1]


@njit(cache=True, inline="always", fastmath=FM)
def _lin4(outr, outi, c, xr0, xi0, xr1, xi1, xr2, xi2, xr3, xi3, n):
    """out[t] = sum_l c[l] x_l[t] for complex scalars c[l] (as re/im arrays of length 4) and re/im split rows x_l."""
    c0r, c0i, c1r, c1i = c[0, 0], c[1, 0], c[0, 1], c[1, 1]
    c2r, c2i, c3r, c3i = c[0, 2], c[1, 2], c[0, 3], c[1, 3]
    for t in range(n):
        outr[t] = (c0r * xr0[t] - c0i * xi0[t] + c1r * xr1[t] - c1i * xi1[t]
                   + c2r * xr2[t] - c2i * xi2[t] + c3r * xr3[t] - c3i * xi3[t])
        outi[t] = (c0r * xi0[t] + c0i * xr0[t] + c1r * xi1[t] + c1i * xr1[t]
                   + c2r * xi2[t] + c2i * xr2[t] + c3r * xi3[t] + c3i * xr3[t])


@njit(cache=True, fastmath=FM)
def _one_k(H, w, mu, gc, sigf_r, sigf_i, fdw, wk, full_c, dm_acc, G_acc, dmk_out):
    nw = w.shape[0]
    eps, U = np.linalg.eigh(np.ascontiguousarray(H[:8, :8]))
    Uh = np.conj(U.T).copy()
    W = Uh @ np.ascontiguousarray(H[:8, 8:])          # 8x4
    V = np.ascontiguousarray(H[8:, :8]) @ U           # 4x8
    # coefficient tables as (re, im) x index, so that _lin4 reads them into registers
    Wrow = np.empty((8, 2, 4))                        # Wrow[a] = W[a, l]
    Vcol = np.empty((8, 2, 4))                        # Vcol[b] = V[l, b]
    for a in range(8):
        for l in range(4):
            Wrow[a, 0, l] = W[a, l].real; Wrow[a, 1, l] = W[a, l].imag
            Vcol[a, 0, l] = V[l, a].real; Vcol[a, 1, l] = V[l, a].imag
    VWr = np.empty((8, 4, 4)); VWi = np.empty((8, 4, 4))
    for a in range(8):
        for i in range(4):
            for j in range(4):
                z = V[i, a] * W[a, j]
                VWr[a, i, j] = z.real; VWi[a, i, j] = z.imag
    gr = np.empty((8, NB)); gi = np.empty((8, NB))
    Sr = np.empty((4, 4, NB)); Si = np.empty((4, 4, NB))
    Fr = np.empty((4, 4, NB)); Fi = np.empty((4, 4, NB))          # G_ff
    WGr = np.empty((8, 4, NB)); WGi = np.empty((8, 4, NB))        # W G_ff
    GVr = np.empty((4, 8, NB)); GVi = np.empty((4, 8, NB))        # G_ff V
    Cr = np.empty((8, 8, NB)); Ci = np.empty((8, 8, NB))          # W G_ff V, then G^_cc in place
    Lr = np.empty((8, NB)); Li = np.empty((8, NB))                # c diagonal of Gloc (full_c)
    dmh = np.zeros((12, 12), np.complex128)
    c2pi = 1.0 / (-2j * np.pi)
    gc2 = gc * gc
    for w0 in range(0, nw, NB):
        n = min(NB, nw - w0)
        c = fdw[w0:w0 + n]
        x0 = w[w0:w0 + n]
        sr = sigf_r[w0:w0 + n]; si = sigf_i[w0:w0 + n]
        # g_a = 1/(x - eps_a + i gc)
        for a in range(8):
            e = eps[a]
            for t in range(n):
                x = x0[t] + mu - e
                q = 1.0 / (x * x + gc2)
                gr[a, t] = x * q
                gi[a, t] = -gc * q
        # S = z_f - H_ff - sum_a VW_a g_a,   z_f = w + mu - sig_f
        for i in range(4):
            for j in range(4):
                hr = -H[8 + i, 8 + j].real; hi = -H[8 + i, 8 + j].imag
                for t in range(n):
                    Sr[i, j, t] = hr; Si[i, j, t] = hi
            for t in range(n):
                Sr[i, i, t] += x0[t] + mu - sr[t]
                Si[i, i, t] -= si[t]
        for a in range(8):
            for i in range(4):
                for j in range(4):
                    mr = VWr[a, i, j]; mi = VWi[a, i, j]
                    for t in range(n):
                        Sr[i, j, t] -= mr * gr[a, t] - mi * gi[a, t]
                        Si[i, j, t] -= mr * gi[a, t] + mi * gr[a, t]
        _inv4(Sr, Si, Fr, Fi, n)
        # WG = W G_ff ; GV = G_ff V ; C = W GV
        for a in range(8):
            for j in range(4):
                _lin4(WGr[a, j], WGi[a, j], Wrow[a], Fr[0, j], Fi[0, j], Fr[1, j], Fi[1, j],
                      Fr[2, j], Fi[2, j], Fr[3, j], Fi[3, j], n)
        for i in range(4):
            for b in range(8):
                _lin4(GVr[i, b], GVi[i, b], Vcol[b], Fr[i, 0], Fi[i, 0], Fr[i, 1], Fi[i, 1],
                      Fr[i, 2], Fi[i, 2], Fr[i, 3], Fi[i, 3], n)
        for a in range(8):
            for b in range(8):
                _lin4(Cr[a, b], Ci[a, b], Wrow[a], GVr[0, b], GVi[0, b], GVr[1, b], GVi[1, b],
                      GVr[2, b], GVi[2, b], GVr[3, b], GVi[3, b], n)
        # G^_cc = g_a g_b C_ab + delta_ab g_a   (in place)
        for a in range(8):
            for b in range(8):
                for t in range(n):
                    pr = gr[a, t] * gr[b, t] - gi[a, t] * gi[b, t]
                    pi = gr[a, t] * gi[b, t] + gi[a, t] * gr[b, t]
                    kr = Cr[a, b, t]; ki = Ci[a, b, t]
                    Cr[a, b, t] = pr * kr - pi * ki
                    Ci[a, b, t] = pr * ki + pi * kr
            for t in range(n):
                Cr[a, a, t] += gr[a, t]
                Ci[a, a, t] += gi[a, t]
        # density matrix in the rotated basis: dm^ += sum_t c (G^_ab - conj G^_ba) / (-2 pi i)
        for a in range(8):
            for b in range(8):
                s_r = 0.0; s_i = 0.0
                for t in range(n):
                    s_r += c[t] * (Cr[a, b, t] - Cr[b, a, t])
                    s_i += c[t] * (Ci[a, b, t] + Ci[b, a, t])
                dmh[a, b] += complex(s_r, s_i) * c2pi
            for j in range(4):
                s1r = 0.0; s1i = 0.0; s2r = 0.0; s2i = 0.0
                for t in range(n):
                    # gcf = g_a WG_aj ; gfc = GV_ja g_a
                    fr = gr[a, t] * WGr[a, j, t] - gi[a, t] * WGi[a, j, t]
                    fi = gr[a, t] * WGi[a, j, t] + gi[a, t] * WGr[a, j, t]
                    hr = gr[a, t] * GVr[j, a, t] - gi[a, t] * GVi[j, a, t]
                    hi = gr[a, t] * GVi[j, a, t] + gi[a, t] * GVr[j, a, t]
                    s1r += c[t] * (fr - hr); s1i += c[t] * (fi + hi)
                    s2r += c[t] * (hr - fr); s2i += c[t] * (hi + fi)
                dmh[a, 8 + j] += complex(s1r, s1i) * c2pi
                dmh[8 + j, a] += complex(s2r, s2i) * c2pi
        for i in range(4):
            for j in range(4):
                s_r = 0.0; s_i = 0.0
                for t in range(n):
                    s_r += c[t] * (Fr[i, j, t] - Fr[j, i, t])
                    s_i += c[t] * (Fi[i, j, t] + Fi[j, i, t])
                dmh[8 + i, 8 + j] += complex(s_r, s_i) * c2pi
        # local Green's function diagonal: f directly, c via (U G^_cc U^+)_ii (only when requested)
        for i in range(4):
            for t in range(n):
                G_acc[w0 + t, 8 + i] += wk * complex(Fr[i, i, t], Fi[i, i, t])
        if full_c:
            for i in range(8):
                for t in range(n):
                    Lr[i, t] = 0.0; Li[i, t] = 0.0
                for a in range(8):
                    for b in range(8):
                        m = wk * U[i, a] * Uh[b, i]
                        mr = m.real; mi = m.imag
                        for t in range(n):
                            Lr[i, t] += mr * Cr[a, b, t] - mi * Ci[a, b, t]
                            Li[i, t] += mr * Ci[a, b, t] + mi * Cr[a, b, t]
                for t in range(n):
                    G_acc[w0 + t, i] += complex(Lr[i, t], Li[i, t])
    T = np.zeros((12, 12), np.complex128)
    T[:8, :8] = U
    for i in range(8, 12):
        T[i, i] = 1.0
    dmk = T @ dmh @ np.conj(T.T)
    for i in range(12):
        for j in range(12):
            dm_acc[i, j] += wk * dmk[i, j]
            dmk_out[i, j] = dmk[i, j]                 # per-k density matrix (for k-dependent Fock terms)


@njit(cache=True, parallel=True)
def ksum(Hk, wk, w, mu, gc, sigf, fdw, nchunk, full_c):
    nk = Hk.shape[0]
    nw = w.shape[0]
    sigf_r = np.ascontiguousarray(sigf.real)
    sigf_i = np.ascontiguousarray(sigf.imag)
    dm_acc = np.zeros((nchunk, 12, 12), np.complex128)
    G_acc = np.zeros((nchunk, nw, 12), np.complex128)
    dmk_all = np.zeros((nk, 12, 12), np.complex128)
    for ch in prange(nchunk):
        for ik in range(ch, nk, nchunk):
            _one_k(Hk[ik], w, mu, gc, sigf_r, sigf_i, fdw, wk[ik], full_c, dm_acc[ch], G_acc[ch], dmk_all[ik])
    dm = np.zeros((12, 12), np.complex128)
    G = np.zeros((nw, 12), np.complex128)
    for ch in range(nchunk):
        dm += dm_acc[ch]
        G += G_acc[ch]
    return dm, G, dmk_all
