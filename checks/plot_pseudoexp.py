"""Figure: theory source -> several pseudo-experiments -> a real map (Wong 2020, Fig. 1 low-res) for reference.
python checks/plot_pseudoexp.py  ->  out/pseudoexp_examples.png (+ pseudo/ examples saved)"""
import sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from style import CMAP_THEORY, CMAP_PSEUDO, CMAP_EXP, norm
from pseudoexp import TheoryCascade, Grid, make_pseudo, sample_params, DEFAULT_PRIOR, save

DIRS = ["runs/sweep_neg", "runs/sweep_pos", "runs/redo", "runs/d01_neg", "runs/d01_pos"]   # later dirs override
cas = TheoryCascade.load(*[d for d in DIRS if Path(d).exists()])
gap = float(np.max(np.diff(cas.nu))) / 2 + 1e-3
print(f"theory: {len(cas.nu)} points, max dnu {np.max(np.diff(cas.nu)):.2f} -> max_nu_gap {gap:.3f}")

sys.path.insert(0, str(Path.home() / "git/tbg-cartoon/src"))
try:
    from load import load_fig1
    wong = load_fig1("low")
except Exception as e:   # reference panel is optional
    print("no Wong data:", e); wong = None

fig, axs = plt.subplots(2, 3, figsize=(16, 10))
a = axs[0, 0]
selw = np.abs(cas.w) <= 75
a.pcolormesh(cas.w[selw], cas.nu, cas.Af[:, selw], cmap=CMAP_THEORY, norm=norm(cas.Af[:, selw]), shading="nearest")
a.set_title("theory source: f-projected A(ω, ν), IPT, 11.6 K", fontsize=11)
a.set_xlabel("ω − E_F (meV)"); a.set_ylabel("filling ν")

for k, ax in enumerate(axs.flat[1:5]):
    rng = np.random.default_rng(100 + k)
    p = sample_params(DEFAULT_PRIOR, rng)
    pe = make_pseudo(cas, p, Grid.like("wong2020-low"), rng, max_nu_gap=gap)
    pe["truth"]["seed"] = 100 + k
    save(pe, f"pseudo/examples/pe_{100 + k}")
    D = pe["didv"]
    ax.pcolormesh(pe["bias"], pe["gate"], D.T, cmap=CMAP_PSEUDO, norm=norm(np.clip(D, 0, None)), shading="nearest")
    ax.set_title(f"pseudo-experiment #{k + 1}: r_cf {p['r_cf']:.2f}, V_mod {p['V_mod']:.1f} mV, σ_E {p['sigma_E']:.1f} meV,\n"
                 f"T {p['T_exp']:.1f} K, κ {p['kappa']:+.2f}, noise {100 * p['noise_white']:.0f} %, jitter {100 * p['col_jitter']:.0f} %",
                 fontsize=10)
    ax.set_xlabel("V_bias (mV)"); ax.set_ylabel("V_gate (V)")

a = axs[1, 2]
if wong is not None:
    a.pcolormesh(wong["bias"], wong["gate"], wong["didv"].T, cmap=CMAP_EXP, norm=norm(np.clip(wong["didv"], 0, None)), shading="nearest")
    a.set_title("real: Wong et al. 2020, Fig. 1 raw dI/dV (low-res)", fontsize=11)
    a.set_xlabel("V_bias (mV)"); a.set_ylabel("V_gate (V)")
else:
    a.axis("off")
fig.suptitle("Pseudo-experiments from the THF + IPT cascade on the Wong 2020 raw-data grid (dI/dV in nS, setpoint −75 mV / −0.55 nA)\n"
             "ν range clipped to the theory’s ±3.8; energy on x, filling on y", fontsize=12)
fig.tight_layout()
out = Path("out/pseudoexp_examples.png"); fig.savefig(out, dpi=120); print("saved", out)
