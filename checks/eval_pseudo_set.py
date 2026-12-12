"""Baseline score and gallery for the pseudo-experiment set of src/pseudo_set.py.

Baseline matcher (same as checks/noise_study.py): nominal gate calibration nu = V_g / 9.5 V, column-normalised
dI/dV smoothed by 1.5 meV, Pearson correlation over |V| <= 60 mV against every grid cascade rendered without
distortions (both filling signs). Reports exact and near hits (|dtheta| <= 0.02 deg, |deps| <= 1, same w0/w1)
per level and profile, plus a gallery (rows: profile, columns: level).

    uv run python checks/eval_pseudo_set.py runs/pseudo_set runs/grid
"""
import sys, json, collections
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "checks"))
from pseudoexp import TheoryCascade, Grid, make_pseudo, nuisance_off
from pseudo_set import mirrored, label, DV, LEVELS, PROFILES
from style import CMAP_PSEUDO, norm

EMAX, STEP = 60.0, 0.05


def prep(didv, bias):
    sel = np.abs(bias) <= EMAX
    M = np.clip(didv[sel], 0, None)
    M = M / (M.mean(0, keepdims=True) + 1e-12)
    return gaussian_filter1d(M, 1.5 / (bias[1] - bias[0]), axis=0)


def main(set_dir, grid_dir):
    set_dir, grid_dir = Path(set_dir), Path(grid_dir)
    bias = Grid.like("wong2020-low").bias
    nu_fine = np.round(np.arange(-4, 4.0001, STEP), 3)
    cand = {}
    for d in sorted(p for p in grid_dir.glob("th*") if p.is_dir()):
        c = mirrored(TheoryCascade.load(d))
        pe = make_pseudo(c, nuisance_off(), Grid(bias, DV * nu_fine), max_nu_gap=0.151, clip_gate=False, noise=False)
        cand[d.name] = prep(pe["didv"], bias)
    res = collections.defaultdict(list); ex = {}
    for tf in sorted((set_dir / "truth").glob("*/*.json")):
        t = json.loads(tf.read_text())
        pd = set_dir / "public" / t["level"] / t["id"]
        didv, gate = np.load(pd / "didv.npy"), np.load(pd / "gate.npy")
        X = prep(didv, bias); x = (X - X.mean()).ravel()
        idx = np.clip(np.round((gate / DV + 4) / STEP).astype(int), 0, len(nu_fine) - 1)
        sc = {n: float(x @ (y := (C[:, idx] - C[:, idx].mean()).ravel()) / (np.linalg.norm(x) * np.linalg.norm(y)))
              for n, C in cand.items()}
        b = label(max(sc, key=sc.get))
        res[(t["level"], t["profile"])].append((int(max(sc, key=sc.get) == t["cascade"]),
            int(abs(b["theta"] - t["theta"]) <= 0.021 and abs(b["eps"] - t["eps"]) <= 1 and b["w0w1"] == t["w0w1"]),
            abs(b["theta"] - t["theta"]), abs(b["eps"] - t["eps"])))
        ex.setdefault((t["profile"], t["level"]), (bias, gate, didv, t))
    lines = ["| profile | " + " | ".join(LEVELS) + " |", "|---|" + "---|" * len(LEVELS)]
    for prof in list(PROFILES) + ["all"]:
        cells = []
        for lev in LEVELS:
            r = [v for (l, p), vs in res.items() for v in vs if l == lev and (prof == "all" or p == prof)]
            r = np.array(r)
            cells.append(f"{100*r[:,0].mean():.0f} / {100*r[:,1].mean():.0f} % (n={len(r)}, |Δθ| {r[:,2].mean():.3f}, |Δε| {r[:,3].mean():.1f})")
        lines.append(f"| {prof} | " + " | ".join(cells) + " |")
    txt = ("Baseline matcher on the pseudo-experiment set, exact / near hit "
           f"({len(cand)} candidate cascades):\n\n" + "\n".join(lines) + "\n")
    (set_dir / "baseline.md").write_text(txt); print(txt)
    profs = list(PROFILES)
    fig, axs = plt.subplots(len(profs), len(LEVELS), figsize=(4.2 * len(LEVELS), 3.2 * len(profs)), sharex=True)
    for i, prof in enumerate(profs):
        for j, lev in enumerate(LEVELS):
            a = axs[i, j]
            if (prof, lev) not in ex: a.axis("off"); continue
            bias_, gate, didv, t = ex[(prof, lev)]
            a.pcolormesh(bias_, gate / DV, didv.T, cmap=CMAP_PSEUDO, norm=norm(didv), shading="nearest", rasterized=True)
            a.set_title(f"{prof}, {lev}\n{t['cascade']}", fontsize=9)
            if j == 0: a.set_ylabel("nominal ν = V_g / 9.5 V")
            if i == len(profs) - 1: a.set_xlabel("V_bias (mV)")
    fig.tight_layout(); fig.savefig(set_dir / "gallery.png", dpi=100)
    print(f"saved {set_dir}/baseline.md, {set_dir}/gallery.png")


if __name__ == "__main__":
    main(*sys.argv[1:3])
