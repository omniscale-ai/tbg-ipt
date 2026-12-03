"""Full cascade from runs/sweep_neg + runs/sweep_pos (+ runs/redo overrides): A(w,nu) maps, mu(nu), n_f(nu),
and the PH-mirror check A(w,nu) vs A(-w,-nu).  python checks/plot_full.py"""
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys as _s; _s.path.insert(0, str(Path(__file__).parent)); from style import CMAP, norm
R = {}
for d in ("runs/sweep_neg", "runs/sweep_pos", "runs/redo"):
    for f in Path(d).glob("nu_*.npz"):
        r = np.load(f); nu = round(float(f.stem[3:]), 2)
        if d == "runs/redo" and not bool(r["converged"]): continue
        R[nu] = r
nus = np.array(sorted(R)); w = R[nus[0]]["w"]
Af = np.array([-R[n]["Gloc"][:, 8:].imag.sum(1) / np.pi for n in nus])
At = np.array([-R[n]["Gloc"].imag.sum(1) / np.pi for n in nus])
mu = np.array([float(R[n]["mu"]) for n in nus]); nf = np.array([float(R[n]["nf"]) for n in nus])
conv = np.array([bool(R[n]["converged"]) for n in nus])
sel = np.abs(w) <= 60
# mirror check
pos = nus[nus > 0]; dev = []
for n in pos:
    if -n in R:
        i, j = list(nus).index(n), list(nus).index(-n)
        dev.append((n, np.abs(Af[i, sel] - Af[j, sel][::-1]).max() / Af[i, sel].max(), mu[i] + mu[j], nf[i] + nf[j] - 1))
print("mirror |A(w,nu)-A(-w,-nu)|/max, mu(nu)+mu(-nu), nf+nf'-1:")
for n, a, m, f in dev: print(f"  {n:4.1f}  {a:.3f}  {m:+7.2f}  {f:+.4f}")
print("not converged:", list(nus[~conv]))
fig = plt.figure(figsize=(14, 6))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.7])
for k, (M, t) in enumerate(((Af, "f-projected A(ω)"), (At, "total local A(ω) (STM proxy)"))):
    a = fig.add_subplot(gs[k])
    a.pcolormesh(w[sel], nus, M[:, sel], cmap=CMAP, shading="nearest", norm=norm(M[:, sel]))
    a.axvline(0, color="0.45", lw=0.5, ls=":"); a.set_xlabel("ω − E_F (meV)"); a.set_title(t)
    for n in nus[~conv]: a.axhline(n, color="#00204d", lw=0.8, ls="--")
    if k == 0: a.set_ylabel("filling ν")
a = fig.add_subplot(gs[2]); a2 = a.twiny()
a.plot(mu, nus, "o-", ms=3, color="C0"); a.set_xlabel("μ (meV)", color="C0")
a2.plot(8 * (nf - 0.5), nus, "s-", ms=3, color="#f18f01"); a2.set_xlabel("ν_f = 8(n_f − ½)", color="#f18f01")
a.grid(alpha=0.3)
T = float(R[nus[0]]["T"])
fig.suptitle(f"THF + DMFT(modified IPT, real axis), symmetric phase, T = {T} K, 127 k-points")
fig.tight_layout(); out = Path("out/cascade_full.png"); fig.savefig(out, dpi=130); print("saved", out)
