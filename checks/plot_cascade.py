"""Cascade map A(w, nu) from a sweep directory: f-projected and total local spectral function.
python checks/plot_cascade.py runs/sweep_pos [--mirror]   (--mirror: fill nu<0 by the PH symmetry of this THF
parameter set, w -> -w; labelled as mirrored in the figure)."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent)); from style import CMAP, norm

d = Path(sys.argv[1]); mirror = "--mirror" in sys.argv
rows = []
for f in sorted(d.glob("nu_*.npz"), key=lambda p: float(p.stem[3:])):
    r = np.load(f)
    G = r["Gloc"]
    rows.append((float(r["nu"]), r["w"], -G[:, 8:].imag.sum(1) / np.pi, -G[:, :8].imag.sum(1) / np.pi,
                 bool(r["converged"]), float(r["mu"])))
nu = np.array([x[0] for x in rows]); w = rows[0][1]
Af = np.array([x[2] for x in rows]); Ac = np.array([x[3] for x in rows])
conv = np.array([x[4] for x in rows])
if mirror:
    m = nu > 1e-6
    nu = np.concatenate([-nu[m][::-1], nu]); Af = np.concatenate([Af[m][::-1, ::-1], Af]); Ac = np.concatenate([Ac[m][::-1, ::-1], Ac])
T = float(np.load(next(d.glob("nu_*.npz")))["T"])
sel = np.abs(w) <= 60
fig, ax = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
for a, M, t in zip(ax, (Af, Af + Ac), ("f-projected A(ω)", "total local A(ω) (STM proxy)")):
    a.pcolormesh(w[sel], nu, M[:, sel], cmap=CMAP, shading="nearest", norm=norm(M[:, sel]))
    a.set_xlabel("ω (meV)"); a.set_title(t)
ax[0].set_ylabel("filling ν")
fig.suptitle(f"THF + DMFT(IPT), symmetric phase, T = {T} K" + ("  [ν<0 mirrored by PH symmetry]" if mirror else ""))
fig.tight_layout()
out = d.parent.parent / "out" / f"cascade_{d.name}.png"; out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=130)
print("saved", out, "| points", len(rows), "| not converged:", [round(x[0], 2) for x in rows if not x[4]])
print("mu(nu):", [(round(x[0], 2), round(x[5], 1)) for x in rows])
