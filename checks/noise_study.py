"""Noise study for the hackathon pseudo-experiments: which kind and how much measurement distortion still lets
a simple matcher find the right grid cascade.

Each noise family switches on one group of instrument parameters of src/pseudoexp.py (all others off) at
levels 0, 0.5, 1, 2, 4 x a nominal value; level 1 is the typical value of DEFAULT_PRIOR (calibrated on Wong 2020).
"combined" switches on all families at once.

Baseline matcher (deliberately simple, not the participants' solution): assume the nominal gate calibration
(nu = V_g / 9.5 V), normalise every gate column to unit mean, smooth with a 1.5 meV Gaussian along bias, and pick
the grid cascade with the highest Pearson correlation over |V| <= 60 mV. Candidates are all grid cascades rendered
without distortions.

    uv run python checks/noise_study.py            -> out/noise_study.{csv,md}, out/noise_gallery.png, out/noise_curves.png
"""
import sys, re, csv, itertools
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "checks"))
from pseudoexp import TheoryCascade, Grid, make_pseudo, nuisance_off
from style import CMAP_PSEUDO, norm

GRID = ROOT / "runs/grid"
DV = 9.5                       # V per unit nu, nominal gate calibration
import os
LEVELS = [float(x) if "." in x else int(x) for x in os.environ.get("NOISE_LEVELS", "0,0.5,1,2,4").split(",")]
TAG = os.environ.get("NOISE_TAG", "")
FAMILIES = {                   # parameter -> value at level 1; scaled linearly with the level
    "white noise":        dict(noise_white=0.035),
    "noise floor":        dict(noise_floor=0.012),
    "1/f noise (bias)":   dict(noise_pink=0.01),
    "column jitter":      dict(col_jitter=0.05),
    "tip glitches":       dict(p_glitch=0.02),
    "energy resolution":  dict(T_exp=2.5, V_mod=1.25, sigma_E=1.0),
    "nu inhomogeneity":   dict(sigma_nu=0.025),
    "gate calibration":   dict(V_cnp=0.5, dV_per_nu=0.03),        # V offset; relative error of the lever arm
    "bias offset":        dict(dE0=0.5),
    "tip gating":         dict(gamma_tip=0.5),                    # meV per unit nu
    "background (tip/T)": dict(kappa=0.15, c1=1e-3, c2=5e-6),
    "c weight at tip":    dict(r_cf=0.3),
}
TRUTHS = ["th1.06_xi10_eps6", "th1.02_xi10_eps5", "th1.08_w0.7_xi10_eps8", "th1.04_w0.9_xi10_eps4",
          "th1.10_xi10_eps10", "th1.00_xi10_eps7"]
SEEDS = [0, 1, 2]
EMAX = 60.0


def label(name):
    m = re.match(r"th([\d.]+)(?:_w([\d.]+))?_xi10_eps(\d+)", name)
    return float(m[1]), float(m[2] or 0.8), int(m[3])


def params_for(fam_values, level, rng):
    p = nuisance_off()
    for fam in fam_values:
        for k, v in FAMILIES[fam].items():
            if k == "dV_per_nu":
                p[k] = DV * (1 + rng.choice([-1, 1]) * v * level)
            elif k in ("V_cnp", "dE0", "gamma_tip", "kappa", "c1", "c2"):
                p[k] = rng.choice([-1, 1]) * v * level
            else:
                p[k] = v * level
    if p["p_glitch"] > 0 and p["noise_white"] == 0:
        pass
    return p


def prep(didv, bias):
    """Column-normalise and smooth; returns the |V| <= EMAX part."""
    sel = np.abs(bias) <= EMAX
    M = np.clip(didv[sel], 0, None)
    M = M / (M.mean(0, keepdims=True) + 1e-12)
    dV = bias[1] - bias[0]
    return gaussian_filter1d(M, 1.5 / dV, axis=0)


def main():
    out = ROOT / "out"; out.mkdir(exist_ok=True)
    names = sorted(d.name for d in GRID.glob("th*") if d.is_dir())
    cas = {n: TheoryCascade.load(GRID / n) for n in names}
    bias = Grid.like("wong2020-low").bias
    nu_fine = np.round(np.arange(0, 4.0001, 0.05), 3)
    ref_grid = Grid(bias, DV * nu_fine)
    cand = {}
    for n, c in cas.items():                       # clean renderings in the nominal frame, rows = nu_fine
        pe = make_pseudo(c, nuisance_off(), ref_grid, max_nu_gap=0.151, clip_gate=False, noise=False)
        cand[n] = prep(pe["didv"], bias)
    print(f"{len(cand)} candidate cascades")

    rows = []
    fams = list(FAMILIES) + ["combined"]
    gallery = {}
    for fam, lev, tr, seed in itertools.product(fams, LEVELS, TRUTHS, SEEDS):
        rng = np.random.default_rng(1000 * seed + LEVELS.index(lev))
        p = params_for(list(FAMILIES) if fam == "combined" else [fam], lev, rng)
        pe = make_pseudo(cas[tr], p, Grid.like("wong2020-low"), rng, max_nu_gap=0.151)
        if tr == TRUTHS[0] and seed == 0:
            gallery[(fam, lev)] = pe
        X = prep(pe["didv"], bias)
        idx = np.clip(np.round(pe["gate"] / DV / 0.05).astype(int), 0, len(nu_fine) - 1)   # nominal frame
        x = (X - X.mean()).ravel()
        score = {}
        for n, C in cand.items():
            y = C[:, idx]; y = (y - y.mean()).ravel()
            score[n] = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
        best = max(score, key=score.get)
        rank = 1 + sorted(score.values(), reverse=True).index(score[tr])
        (t0, w0, e0), (t1, w1, e1) = label(tr), label(best)
        rows.append(dict(family=fam, level=lev, truth=tr, seed=seed, best=best, rank=rank,
                         exact=int(best == tr), dtheta=round(abs(t1 - t0), 3), deps=abs(e1 - e0), dw=round(abs(w1 - w0), 2),
                         near=int(abs(t1 - t0) <= 0.021 and abs(e1 - e0) <= 1 and w1 == w0)))
    with open(out / f"noise_study{TAG}.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0]); wr.writeheader(); wr.writerows(rows)

    # summary table
    def agg(fam, lev, key):
        v = [r[key] for r in rows if r["family"] == fam and r["level"] == lev]
        return np.mean(v)
    lines = ["| family | " + " | ".join(f"×{l}" for l in LEVELS) + " |", "|---|" + "---|" * len(LEVELS)]
    for fam in fams:
        cells = [f"{100 * agg(fam, l, 'exact'):.0f} / {100 * agg(fam, l, 'near'):.0f}" for l in LEVELS]
        lines.append(f"| {fam} | " + " | ".join(cells) + " |")
    lines2 = ["| family | " + " | ".join(f"×{l}" for l in LEVELS) + " |", "|---|" + "---|" * len(LEVELS)]
    for fam in fams:
        cells = [f"{agg(fam, l, 'dtheta'):.3f} / {agg(fam, l, 'deps'):.1f} / {agg(fam, l, 'dw'):.2f}" for l in LEVELS]
        lines2.append(f"| {fam} | " + " | ".join(cells) + " |")
    n_trials = len(TRUTHS) * len(SEEDS)
    (out / f"noise_study{TAG}.md").write_text(
        f"Recovery of the true grid cascade ({len(cand)} candidates, {n_trials} trials per cell).\n\n"
        "Exact / near hit, % (near: |Δθ| ≤ 0.02°, |Δε| ≤ 1, same w0/w1):\n\n" + "\n".join(lines) +
        "\n\nMean error |Δθ| (deg) / |Δε| / |Δ(w0/w1)|:\n\n" + "\n".join(lines2) + "\n")
    print((out / f"noise_study{TAG}.md").read_text())

    # gallery: rows = family, columns = level; energy on x, nominal nu on y
    fig, axs = plt.subplots(len(fams), len(LEVELS), figsize=(2.6 * len(LEVELS), 1.9 * len(fams)), sharex=True, sharey=True)
    for i, fam in enumerate(fams):
        for j, lev in enumerate(LEVELS):
            pe = gallery[(fam, lev)]; a = axs[i, j]
            a.pcolormesh(pe["bias"], pe["gate"] / DV, pe["didv"].T, cmap=CMAP_PSEUDO, norm=norm(pe["didv"]),
                         shading="nearest", rasterized=True)
            if i == 0: a.set_title(f"level ×{lev}", fontsize=10)
            if j == 0: a.set_ylabel(fam, fontsize=9)
    for a in axs[-1]: a.set_xlabel("V_bias (mV)", fontsize=9)
    fig.suptitle(f"Pseudo-experiments of {TRUTHS[0]} (y: nominal ν = V_g / {DV} V)", y=1.0)
    fig.tight_layout(); fig.savefig(out / f"noise_gallery{TAG}.png", dpi=110); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    cm = plt.get_cmap("tab20")
    for k, fam in enumerate(fams):
        st = dict(lw=3, color="k") if fam == "combined" else dict(lw=1.5, color=cm(k))
        axs[0].plot(LEVELS, [100 * agg(fam, l, "exact") for l in LEVELS], marker="o", label=fam, **st)
        axs[1].plot(LEVELS, [100 * agg(fam, l, "near") for l in LEVELS], marker="o", **st)
    for a, t in zip(axs, ("exact cascade found, %", "near cascade found, %")):
        a.set_xlabel("noise level (× typical Wong 2020 value)"); a.set_title(t); a.set_ylim(-3, 103); a.grid(alpha=.3)
    axs[0].legend(fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(out / f"noise_curves{TAG}.png", dpi=120)
    print("saved out/noise_study.csv/.md, out/noise_gallery.png, out/noise_curves.png")


if __name__ == "__main__":
    main()
