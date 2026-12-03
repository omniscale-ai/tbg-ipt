"""Pick the experiment colormap next to theory (blue) and pseudo-experiment (red). -> out/cmap_triplet.png"""
import sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap as LSC, PowerNorm
sys.path.insert(0, str(Path(__file__).parents[1] / "src")); sys.path.insert(0, str(Path.home() / "git/tbg-cartoon/src"))
from pseudoexp import TheoryCascade, load as load_pe
from load import load_fig1

def nrm(M): return PowerNorm(0.6, 0, np.percentile(np.clip(M, 0, None), 99.5))
C = {
 "theory: brand blue": LSC.from_list("t", ["#f7fafd", "#d5e4f5", "#008ce3", "#00204d"]),
 "pseudo-exp: brand red": LSC.from_list("p", ["#fdf9f6", "#f6cfc4", "#db4f3d", "#7a1c12"]),
 "exp: graphite (graphene black)": LSC.from_list("g", ["#fafaf8", "#d9d9d4", "#6e6e6a", "#0a0a0a"]),
 "exp: green (healthy green)": LSC.from_list("e", ["#f7fcf9", "#c9ecdf", "#00a987", "#004d3d"]),
 "exp: amber (shiny yellow)": LSC.from_list("a", ["#fffbf0", "#ffe7a3", "#e8a400", "#6b4400"]),
 "exp: violet": LSC.from_list("v", ["#faf8fd", "#e2d8f1", "#7b52b9", "#2e1556"]),
}
cas = TheoryCascade.load("runs/sweep_neg", "runs/sweep_pos", "runs/redo", "runs/d01_neg", "runs/d01_pos")
pe = load_pe("pseudo/examples/pe_100"); W = load_fig1("low")
sel = np.abs(cas.w) <= 75
fig, axs = plt.subplots(2, 3, figsize=(16, 10))
for ax, (t, cm) in zip(axs.flat, C.items()):
    if t.startswith("theory"):
        ax.pcolormesh(cas.w[sel], cas.nu, cas.Af[:, sel], cmap=cm, norm=nrm(cas.Af[:, sel]), shading="nearest"); ax.set_ylabel("filling ν")
    elif t.startswith("pseudo"):
        ax.pcolormesh(pe["bias"], pe["gate"], pe["didv"].T, cmap=cm, norm=nrm(pe["didv"]), shading="nearest"); ax.set_ylabel("V_gate (V)")
    else:
        ax.pcolormesh(W["bias"], W["gate"], W["didv"].T, cmap=cm, norm=nrm(W["didv"]), shading="nearest"); ax.set_ylabel("V_gate (V)")
    ax.set_title(t, fontsize=12); ax.set_xlabel("energy / V_bias (meV)")
fig.suptitle("Colour coding: theory (blue) · pseudo-experiment (red) · experiment (candidates, Wong 2020 raw dI/dV)", fontsize=13)
fig.tight_layout(); fig.savefig("out/cmap_triplet.png", dpi=110); print("saved out/cmap_triplet.png")
