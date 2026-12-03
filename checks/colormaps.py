"""Colormap variants for the cascade map (f-projected A(w, nu)), to pick a softer look.
python checks/colormaps.py  ->  out/cmap_compare.png"""
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, Normalize

R = {}
for d in ("runs/sweep_neg", "runs/sweep_pos", "runs/redo"):
    for f in Path(d).glob("nu_*.npz"):
        r = np.load(f)
        if bool(r["converged"]): R[round(float(f.stem[3:]), 2)] = r
nus = np.array(sorted(R)); w = R[nus[0]]["w"]; sel = np.abs(w) <= 60
A = np.array([-R[n]["Gloc"][:, 8:].imag.sum(1) / np.pi for n in nus])[:, sel]
Ac = np.array([-R[n]["Gloc"][:, :8].imag.sum(1) / np.pi for n in nus])[:, sel]
vmax = np.percentile(A, 99.5)

brand = LinearSegmentedColormap.from_list("brand", ["#ffffff", "#d5e4f5", "#008ce3", "#00204d"])
paper = LinearSegmentedColormap.from_list("paper", ["#fbf6f1", "#c9ddef", "#2e7fc8", "#0b2a66"])
brand_red = LinearSegmentedColormap.from_list("brand_red", ["#fdf9f6", "#f6cfc4", "#db4f3d", "#7a1c12"])
amber = LinearSegmentedColormap.from_list("amber", ["#fdfaf3", "#f9dfa6", "#e08a1e", "#7a3b06"])
variants = [
    ("magma reversed: light ground, γ = 0.6", "magma_r", PowerNorm(0.6, 0, vmax)),
    ("brand red: cream → red → burgundy, γ = 0.6", brand_red, PowerNorm(0.6, 0, vmax)),
    ("amber: cream → orange → brown, γ = 0.6", amber, PowerNorm(0.6, 0, vmax)),
    ("OrRd, γ = 0.6", "OrRd", PowerNorm(0.6, 0, vmax)),
    ("RdPu, γ = 0.6", "RdPu", PowerNorm(0.6, 0, vmax)),
    ("Greens, γ = 0.6", "Greens", PowerNorm(0.6, 0, vmax)),
]
fig, axs = plt.subplots(2, 3, figsize=(14, 9.5), sharex=True, sharey=True)
for ax, (t, cm, nrm) in zip(axs.flat, variants):
    if cm == "fc":
        # white background; f weight tints towards blue, c weight towards orange (power-law softened)
        f = np.clip(A / vmax, 0, 1) ** 0.6
        c = np.clip(Ac / np.percentile(Ac, 99.5), 0, 1) ** 0.6
        blue, orange = np.array([0.10, 0.35, 0.80]), np.array([0.93, 0.55, 0.20])
        img = 1 - f[..., None] * (1 - blue) - 0.6 * c[..., None] * (1 - orange)
        img = np.clip(img, 0, 1)
        ax.imshow(img, extent=[w[sel][0], w[sel][-1], nus[0] - 0.1, nus[-1] + 0.1], origin="lower", aspect="auto", interpolation="nearest")
    else:
        ax.pcolormesh(w[sel], nus, A, cmap=cm, norm=nrm, shading="nearest")
    ax.axvline(0, color="0.5", lw=0.5, ls=":"); ax.set_title(t, fontsize=11)
for ax in axs[1]: ax.set_xlabel("ω − E_F (meV)")
for ax in axs[:, 0]: ax.set_ylabel("filling ν")
fig.suptitle("f-projected A(ω, ν), THF + IPT, T = 11.6 K — colormap variants (γ: power-law norm, softens bright peaks; no interpolation between ν points)")
fig.tight_layout(); out = Path("out/cmap_compare_warm.png"); fig.savefig(out, dpi=110); print("saved", out)
