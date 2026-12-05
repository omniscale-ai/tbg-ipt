"""Compare Lorenzo Crippa's cascade #2 (symmetric, no strain, T = 11.6 K; ref/lorenzo_2026-12-06/for_ai/cascade_plot_2,
columns: occupation = nu + 12, omega in meV, total momentum-averaged A) with our base and full models at 11.6 K.
Pinned = global maximum of the TOTAL spectral function within |w| <= 60 meV lies within 4 meV of E_F
(the same rule as for Fig. 4, applied to the total A since that is what Lorenzo's file holds).
Writes out/lorenzo_vs_ours.png and prints pinned windows for nu > 0 and |nu| of nu < 0."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "checks"))
from style import CMAP_THEORY, norm

d = np.loadtxt(ROOT / "ref/lorenzo_2026-12-06/for_ai/cascade_plot_2/aw_tot.dat")
nuL = np.unique(d[:, 0]); wL = np.unique(d[:, 1])
AL = d[:, 2].reshape(len(nuL), len(wL)); nuL = nuL - 12.0


def load(*dirs):
    R = {}
    for dd in dirs:
        for f in (ROOT / dd).glob("nu_*.npz"):
            r = np.load(f, allow_pickle=True)
            if bool(r["converged"]):
                R[round(float(f.stem[3:]), 2)] = r
    nus = np.array(sorted(R)); w = R[nus[0]]["w"]
    A = np.array([-R[n]["Gloc"].imag.sum(1) / np.pi for n in nus])
    return nus, w, A


def windows(nus, w, A, thr=4.0):
    sel = np.abs(w) <= 60
    pin = np.abs(w[sel][np.argmax(A[:, sel], 1)]) < thr
    out, cur = [], None
    for n, p in zip(nus, pin):
        if p and cur is None: cur = [n, n]
        elif p: cur[1] = n
        elif cur is not None: out.append(tuple(cur)); cur = None
    if cur is not None: out.append(tuple(cur))
    return out


fmt = lambda ws: ", ".join(f"{a:.2f}–{b:.2f}" for a, b in ws) or "—"
pos = nuL >= 0; neg = nuL <= 0
print("Lorenzo #2, nu>0 :", fmt(windows(nuL[pos], wL, AL[pos])))
print("Lorenzo #2, |nu| (nu<0, mirrored w):", fmt(windows(-nuL[neg][::-1], -wL[::-1], AL[neg][::-1, ::-1])))
print("Paper Fig. 4(a), IPT 10 K:         0.43–0.75, 1.48–1.88, 2.60–2.87, 3.73–3.77")
models = {"Ours, base (Gautam)": ("runs/terms/base_sweep",), "Ours, full": ("runs/terms/full_sweep", "runs/atsat/full_pos"),
          "Ours, Lorenzo's MF": ("runs/lmf/lmf_pos",)}
models = {k: v for k, v in models.items() if any((ROOT / d).exists() for d in v)}
M = {}
for k, dirs in models.items():
    M[k] = load(*dirs)
    print(f"{k:20s} (total A):", fmt(windows(*M[k])))

fig, axs = plt.subplots(1, 1 + len(models), figsize=(5 * (1 + len(models)), 6.2), sharey=True)
panels = [("Lorenzo #2, CT-QMC, 11.6 K", wL, nuL[pos], AL[pos])] + [(k, v[1], v[0], v[2]) for k, v in M.items()]
for ax, (t, w, nu, A) in zip(axs, panels):
    sel = np.abs(w) <= 60
    ax.pcolormesh(w[sel], nu, A[:, sel], cmap=CMAP_THEORY, norm=norm(A[:, sel]), shading="nearest")
    ax.axvline(0, color="#4a5a72", lw=.6, ls=":"); ax.set_title(t, loc="left"); ax.set_xlabel("ω − E_F (meV)")
axs[0].set_ylabel("filling ν"); axs[0].set_ylim(0, 4)
fig.tight_layout(); fig.savefig(ROOT / "out/lorenzo_vs_ours.png", dpi=110)
print("figure: out/lorenzo_vs_ours.png")
