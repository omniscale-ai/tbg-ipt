"""Slide figure: theory (blue) -> two pseudo-experiments (red) -> real experiment (graphite), one row.
python checks/plot_pseudoexp_row.py  ->  out/pseudoexp_row.png"""
import sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
sys.path.insert(0, str(Path.home() / "git/tbg-cartoon/src"))
from style import CMAP_THEORY, CMAP_PSEUDO, CMAP_EXP, norm
from pseudoexp import TheoryCascade, Grid, make_pseudo, sample_params, DEFAULT_PRIOR
from load import load_fig1

DIRS = ["runs/d01_neg", "runs/d01_pos", "runs/redo"]   # nu=+1.8 from the converged sample_len-6 redo
cas = TheoryCascade.load(*[d for d in DIRS if Path(d).exists()])
gap = float(np.max(np.diff(cas.nu))) / 2 + 1e-3
print(f"theory: {len(cas.nu)} points, max dnu {np.max(np.diff(cas.nu)):.2f}")
W = load_fig1("low")

plt.rcParams.update({"font.size": 13})
fig, axs = plt.subplots(1, 4, figsize=(20, 5.6), gridspec_kw=dict(wspace=0.32))
sel = np.abs(cas.w) <= 75
a = axs[0]
a.pcolormesh(cas.w[sel], cas.nu, cas.Af[:, sel], cmap=CMAP_THEORY, norm=norm(cas.Af[:, sel]), shading="nearest")
a.set_title("Theory\nIPT, f-projected A(ω, ν)"); a.set_xlabel("ω − E_F (meV)"); a.set_ylabel("filling ν")

for k, (ax, seed) in enumerate(zip(axs[1:3], (101, 103))):
    rng = np.random.default_rng(seed)
    p = sample_params(DEFAULT_PRIOR, rng)
    pe = make_pseudo(cas, p, Grid.like("wong2020-low"), rng, max_nu_gap=gap)
    ax.pcolormesh(pe["bias"], pe["gate"], pe["didv"].T, cmap=CMAP_PSEUDO, norm=norm(pe["didv"]), shading="nearest")
    ax.set_title(f"Pseudo-experiment {k + 1}\nr_cf {p['r_cf']:.2f}, σ_E {p['sigma_E']:.1f} meV, noise {100 * p['noise_white']:.0f} %")
    ax.set_xlabel("V_bias (mV)"); ax.set_ylabel("V_gate (V)")

a = axs[3]
a.pcolormesh(W["bias"], W["gate"], W["didv"].T, cmap=CMAP_EXP, norm=norm(W["didv"]), shading="nearest")
a.set_title("Experiment\nWong et al. 2020, raw dI/dV"); a.set_xlabel("V_bias (mV)"); a.set_ylabel("V_gate (V)")
fig.savefig("out/pseudoexp_row.png", dpi=130, bbox_inches="tight"); print("saved out/pseudoexp_row.png")
