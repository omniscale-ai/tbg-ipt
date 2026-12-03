"""Hartree-Fock decoupling of the local THF interaction terms by Wick's theorem, generated from their definitions.

Each term of arXiv:2509.18256 Eqs. (S1.15)-(S1.18) that involves only k-summed c operators is local:
(1/N0) sum_{k1,k2,q} ... = sum_R (...)_R with c_R = N0^{-1/2} sum_k e^{ikR} c_k. Its mean-field energy per moire cell
e[rho] is evaluated with Wick's theorem in the local density matrix rho_ij = <g_i^+ g_j> (= dm^T of the lattice code,
averaged over k), and the Hartree-Fock Hamiltonian is h_ij = d e / d rho_ij, so that H_MF = sum_k g^+_k h g_k.

Local basis: 24 spin-orbitals = spin (x) [4 Gamma3 c (a=1,2), 4 Gamma1+Gamma2 c (a=3,4), 4 f (alpha=1,2)],
each 4-block = valley (x) orbital, valley eta=+ first. This is Gautam Rai's / Song-Bernevig's basis (M sigma_x in
the Gamma1+Gamma2 block); the interaction terms are taken in the same basis.

Terms: "W" (S1.15) and "J" (S1.16) are used only to validate the machinery against Gautam's mean_field_terms;
"Jt" (S1.17, double hybridisation) and "K" (S1.18, density hybridisation) are the new ones.
K prefactor: (S1.18) reads K/(N0 Omega0); with K = 4.887 meV that is dimensionally inconsistent with the other terms,
so the local coefficient is taken as K (assumption, to confirm with the authors). In the first K term the f momentum
is printed as k1-k2-k3, which does not conserve momentum; the local form uses the conserving k2+k3-k1, as in the
second term.
"""
import numpy as np

ETAS = (+1, -1)


def idx(kind, orb, eta, s):
    """kind 'c' with orb a=1..4, or 'f' with orb alpha=1,2; eta=+-1; s=0,1."""
    v = 0 if eta == +1 else 1
    if kind == "c":
        base = 0 if orb <= 2 else 4
        o = (orb - 1) if orb <= 2 else (orb - 3)
    else:
        base, o = 8, orb - 1
    return 12 * s + base + 2 * v + o


def _pair(a, b):
    """<a b> as (const, sign, (i, j)) meaning const + sign * rho[i, j], or None if it vanishes."""
    (da, ia), (db, ib) = a, b
    if da and not db:
        return (0.0, 1.0, (ia, ib))                      # <g_i^+ g_j> = rho_ij
    if not da and db:
        return (1.0 if ia == ib else 0.0, -1.0, (ib, ia))  # <g_i g_j^+> = delta_ij - rho_ji
    return None


def _contractions(ops):
    """Wick: list of (sign, [pairs]) for a 2- or 4-operator string."""
    if len(ops) == 2:
        p = _pair(ops[0], ops[1])
        return [(1.0, [p])] if p else []
    out = []
    for sign, (x, y), (z, w) in ((1.0, (0, 1), (2, 3)), (-1.0, (0, 2), (1, 3)), (1.0, (0, 3), (1, 2))):
        p, q = _pair(ops[x], ops[y]), _pair(ops[z], ops[w])
        if p and q:
            out.append((sign, [p, q]))
    return out


def _val(p, rho):
    c, s, (i, j) = p
    return c + s * rho[i, j]


def energy_and_h(terms, rho):
    """terms: list of (coef, ops); ops = [(dagger, index), ...]. Returns (e, h) with h_ij = de/drho_ij."""
    e = 0j
    h = np.zeros_like(rho, dtype=complex)
    for coef, ops in terms:
        for sign, pairs in _contractions(ops):
            if len(pairs) == 1:
                (p,) = pairs
                e += coef * sign * _val(p, rho)
                h[p[2]] += coef * sign * p[1]
            else:
                p, q = pairs
                vp, vq = _val(p, rho), _val(q, rho)
                e += coef * sign * vp * vq
                h[p[2]] += coef * sign * p[1] * vq
                h[q[2]] += coef * sign * vp * q[1]
    return e, h


C, F = "c", "f"


def _no(coef, op1, op2, op3, op4):
    """coef * :op1 op2: :op3 op4: (normal ordering w.r.t. CNP, <g^+ g>_0 = delta/2) as plain operator strings."""
    out = [(coef, [op1, op2, op3, op4])]
    if op1[1] == op2[1]:
        out.append((-0.5 * coef, [op3, op4]))
    if op3[1] == op4[1]:
        out.append((-0.5 * coef, [op1, op2]))
    return out


def terms_W(W1, W3):
    t = []
    for al in (1, 2):
        for eta in ETAS:
            for s in (0, 1):
                for a in (1, 2, 3, 4):
                    Wa = W1 if a <= 2 else W3
                    for eta2 in ETAS:
                        for s2 in (0, 1):
                            fi = idx(F, al, eta, s); ci = idx(C, a, eta2, s2)
                            t += _no(Wa, (True, fi), (False, fi), (True, ci), (False, ci))
    return t


def terms_J(J):
    """(S1.16): -J/2 sum [eta eta' + (-1)^(a+a')] :f+_{a eta s} f_{a' eta' s'}: :c+_{a'+2 eta' s'} c_{a+2 eta s}:"""
    t = []
    for al in (1, 2):
        for eta in ETAS:
            for s in (0, 1):
                for al2 in (1, 2):
                    for eta2 in ETAS:
                        for s2 in (0, 1):
                            g = eta * eta2 + (-1) ** (al + al2)
                            if g == 0:
                                continue
                            t += _no(-0.5 * J * g, (True, idx(F, al, eta, s)), (False, idx(F, al2, eta2, s2)),
                                     (True, idx(C, al2 + 2, eta2, s2)), (False, idx(C, al + 2, eta, s)))
    return t


def _hc(t):
    return [(np.conj(c), [(not d, i) for d, i in reversed(ops)]) for c, ops in t]


def terms_Jt(J):
    """(S1.17): -J/4 sum [eta eta' - (-1)^(a+a')] f+_{a eta s} f+_{a' eta' s'} c_{a'+2 eta' s'} c_{a+2 eta s} + h.c."""
    t = []
    for al in (1, 2):
        for eta in ETAS:
            for s in (0, 1):
                for al2 in (1, 2):
                    for eta2 in ETAS:
                        for s2 in (0, 1):
                            g = eta * eta2 - (-1) ** (al + al2)
                            if g == 0:
                                continue
                            t.append((-0.25 * J * g, [(True, idx(F, al, eta, s)), (True, idx(F, al2, eta2, s2)),
                                                      (False, idx(C, al2 + 2, eta2, s2)), (False, idx(C, al + 2, eta, s))]))
    return t + _hc(t)


def terms_K(K):
    """(S1.18), local: K sum eta eta' ( c+_{abar eta s} c_{a+2 eta s} f+_{a eta' s'} c_{a+2 eta' s'}
                                        - f+_{a eta' s'} c_{a+2 eta' s'} c+_{abar+2 eta s} c_{a eta s} ) + h.c."""
    t = []
    for al in (1, 2):
        ab = 3 - al
        for eta in ETAS:
            for s in (0, 1):
                for eta2 in ETAS:
                    for s2 in (0, 1):
                        g = K * eta * eta2
                        t.append((g, [(True, idx(C, ab, eta, s)), (False, idx(C, al + 2, eta, s)),
                                      (True, idx(F, al, eta2, s2)), (False, idx(C, al + 2, eta2, s2))]))
                        t.append((-g, [(True, idx(F, al, eta2, s2)), (False, idx(C, al + 2, eta2, s2)),
                                       (True, idx(C, ab + 2, eta, s)), (False, idx(C, al, eta, s))]))
    return t + _hc(t)


def rho_from_dm(dm):
    """Local 24x24 rho from the code's per-spin dm (= rho^T), same for both spins."""
    r = np.zeros((24, 24), complex)
    r[:12, :12] = dm.T
    r[12:, 12:] = dm.T
    return r


_CACHE = {}


def h_mf(name, coupling, dm):
    """12x12 spin-up Hartree-Fock matrix of term `name` ('Jt', 'K', 'J', 'W') at the per-spin dm."""
    key = (name, coupling)
    if key not in _CACHE:
        _CACHE[key] = {"J": terms_J, "Jt": terms_Jt, "K": terms_K}[name](coupling) if name != "W" else terms_W(*coupling)
    _, h = energy_and_h(_CACHE[key], rho_from_dm(dm))
    return h[:12, :12]
