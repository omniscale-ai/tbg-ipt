"""Figures for the deck "THF + IPT: which corrections matter" (2026-12-04): variants of the mean field and the U, T scan.
Each variant merges its sweep with the top of the cascade recomputed after the atomic-saturation fix (runs/atsat)
and the points filled from neighbours (src/fill.py). Only converged points are used.
Pinned = global f maximum within |w| < 4 meV (fig4ref.our_ridge); ridge = f maximum below -4 meV.
Writes out/deck/*.png.   uv run python checks/deck_figs.py"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "checks"))
from fig4ref import paper_ridge, our_ridge
from style import CMAP_THEORY, norm

OUT = ROOT / "out/deck"; OUT.mkdir(parents=True, exist_ok=True)
INK, SLATE, RULE, BG = "#1a2433", "#4a5a72", "#d6dde7", "#ffffff"
PAPER_WIN = [(0.43, 0.75), (1.48, 1.88), (2.60, 2.87), (3.73, 3.77)]
nup, ra, pinp = paper_ridge()
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": SLATE, "axes.labelcolor": INK,
                     "xtick.color": SLATE, "ytick.color": SLATE, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.facecolor": BG, "figure.facecolor": BG})
R_ = lambda *p: [ROOT / x for x in p]
VARIANTS = {  # name: (dirs, later overrides earlier), colour
    "Base (Gautam)": (R_("runs/terms/base_sweep"), "#db4f3d"),
    "Full − U2": (R_("runs/atsat/full_noU2_pos"), "#008ce3"),
    "Base + U2": (R_("runs/terms/u2_sweep", "runs/atsat/u2_pos"), "#c98a00"),
    "Full": (R_("runs/terms/full_sweep", "runs/atsat/full_pos"), "#00a987"),
}
MSZ = R_("runs/night/msz_full_pos")
UV = [50, 54, 57.95, 62, 66]


def u_dirs(U):
    if U == 57.95:
        return VARIANTS["Full"][0]
    return R_(f"runs/night/full_U{U}_T11.6", f"runs/atsat/full_U{U}_T11.6")


T_DIRS = {5: R_("runs/night/full_U57.95_T5", "runs/atsat/full_T5", "runs/atsat/full_T5_end"),
          11.6: VARIANTS["Full"][0],
          20: R_("runs/night/full_U57.95_T20", "runs/atsat/full_U57.95_T20")}


def load(dirs):
    R = {}
    for i, d in enumerate(dirs):
        for f in Path(d).glob("nu_*.npz"):
            n = round(float(f.stem[3:]), 2)
            if n < 0:
                continue
            r = np.load(f, allow_pickle=True)
            if bool(r["converged"]):
                R[n] = r
            elif i == 0 and n not in R:
                R[n] = None                       # remember a hole
    return dict(sorted(R.items()))


def stats(R):
    nus = [n for n, r in R.items() if r is not None]
    peak = np.array([our_ridge(R[n])[1] for n in nus]); ridge = np.array([our_ridge(R[n])[0] for n in nus])
    return np.array(nus), peak, ridge


def windows(R, step):
    nus, peak, _ = stats(R)
    out, cur = [], None
    for n, p in zip(nus, np.abs(peak) < 4):
        if p and cur is None: cur = [n, n]
        elif p: cur[1] = n
        elif cur is not None: out.append(cur); cur = None
    if cur is not None: out.append(cur)
    return [(a - step / 2, b + step / 2) for a, b in out]


def holes(R):
    return [n for n, r in R.items() if r is None]


def Amap(R):
    nus = [n for n, r in R.items() if r is not None]
    w = R[nus[0]]["w"]; sel = np.abs(w) <= 60
    return w[sel], np.array(nus), np.array([-R[n]["Gloc"][:, 8:].imag.sum(1)[sel] / np.pi for n in nus])


def gantt(ax, rows, title=None):
    """rows: list of (label, windows, holes, colour). Paper row first."""
    for i, (lab, ws, hs, c) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.axhline(y, color=RULE, lw=1, zorder=0)
        for a, b in ws:
            ax.add_patch(plt.Rectangle((a, y - 0.3), b - a, 0.6, color=c, lw=0, zorder=2))
        for h in hs:
            ax.plot(h, y, marker="x", ms=7, mew=1.6, color=SLATE, zorder=3)
    for a, b in PAPER_WIN:
        ax.axvspan(a, b, color="#1a2433", alpha=0.07, lw=0, zorder=0)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(0, 4.05); ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("filling ν"); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    for x in (1, 2, 3, 4):
        ax.axvline(x, color=SLATE, lw=0.6, ls=":", zorder=1)
    if title: ax.set_title(title, loc="left", fontsize=14, color=INK)


# ---- 1. cascade maps of the four variants
fig, axs = plt.subplots(1, 4, figsize=(17, 6.2), sharey=True)
for ax, (name, (dirs, c)) in zip(axs, VARIANTS.items()):
    R = load(dirs); w, nus, A = Amap(R)
    ax.pcolormesh(w, nus, A, cmap=CMAP_THEORY, norm=norm(A), shading="nearest")
    for a, b in PAPER_WIN:
        ax.plot([57, 57], [a, b], color=INK, lw=4, solid_capstyle="butt")
    ax.axvline(0, color=SLATE, lw=0.6, ls=":")
    ax.set_title(name, loc="left", fontsize=15, color=INK); ax.set_xlabel("ω − E_F (meV)")
    ax.set_xticks([-40, -20, 0, 20, 40])
axs[0].set_ylabel("filling ν"); axs[0].set_ylim(-0.05, 4.05)
fig.text(0.995, 0.01, "black bars at right edge: pinned windows of Fig. 4(a), 2509.18256", ha="right", color=SLATE, fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "maps_variants.png", dpi=110); plt.close(fig)

# ---- 2. pinned windows of the variants
rows = [("Paper, Fig. 4(a)", PAPER_WIN, [], INK)]
for name, (dirs, c) in VARIANTS.items():
    R = load(dirs); rows.append((name, windows(R, 0.1), holes(R), c))
Rm = load(MSZ); rows.append(("Full, Mσz basis", windows(Rm, 0.1), [h for h in holes(Rm)], "#00a987"))
fig, ax = plt.subplots(figsize=(13, 4.6))
gantt(ax, rows)
fig.text(0.995, 0.01, "bars: f peak within 4 meV of E_F · ×: point not converged · grey bands: paper windows",
         ha="right", color=SLATE, fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "windows_variants.png", dpi=110); plt.close(fig)

# ---- 3. ridge position vs filling, variants vs paper
fig, ax = plt.subplots(figsize=(11.5, 7.2))
pm = ~pinp
ax.scatter(ra[pm], nup[pm], s=6, color=INK, alpha=0.5, label="Paper, Fig. 4(a)", zorder=1)
for name, (dirs, c) in VARIANTS.items():
    nus, peak, ridge = stats(load(dirs)); un = np.abs(peak) >= 4
    cut = (np.diff(un.astype(int)) != 0) | (np.abs(np.diff(ridge)) > 8)
    seg = np.split(np.arange(len(nus)), np.where(cut)[0] + 1)
    for s in seg:
        if un[s[0]]:
            ax.plot(ridge[s], nus[s], "-o", color=c, lw=2, ms=5, zorder=3)
    ax.plot([], [], "-o", color=c, lw=2, ms=5, label=name)
ax.set_xlim(-60, 0); ax.set_ylim(0, 4.05); ax.set_xlabel("f ridge below E_F (meV)"); ax.set_ylabel("filling ν")
ax.grid(axis="x", color=RULE, lw=0.8); ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=13, markerscale=1.6)
fig.tight_layout(); fig.savefig(OUT / "ridge_variants.png", dpi=110); plt.close(fig)

# ---- 4. windows for the U and T scans
blues = ["#9cc9ef", "#4fa6e6", "#008ce3", "#005a9e", "#00204d"]
rowsU = [("Paper", PAPER_WIN, [], INK)] + [(f"U₁ = {U:g} meV", windows(load(u_dirs(U)), 0.1), holes(load(u_dirs(U))), b)
                                           for U, b in zip(UV, blues)]
tcol = {5: "#9cc9ef", 11.6: "#008ce3", 20: "#00204d"}
rowsT = [("Paper (10 K)", PAPER_WIN, [], INK)] + [(f"T = {T:g} K", windows(load(d), 0.1), holes(load(d)), tcol[T])
                                                  for T, d in T_DIRS.items()]
fig, axs = plt.subplots(2, 1, figsize=(13, 7.6), gridspec_kw=dict(height_ratios=[6, 4]))
gantt(axs[0], rowsU, "Interaction U₁ at T = 11.6 K (full model)")
gantt(axs[1], rowsT, "Temperature at U₁ = 57.95 meV (full model)")
fig.tight_layout(); fig.savefig(OUT / "windows_UT.png", dpi=110); plt.close(fig)

# ---- 5. ridge vs filling for the U scan
fig, ax = plt.subplots(figsize=(11.5, 7.2))
ax.scatter(ra[pm], nup[pm], s=6, color=INK, alpha=0.5, label="Paper, Fig. 4(a)", zorder=1)
for U, c in zip(UV, blues):
    nus, peak, ridge = stats(load(u_dirs(U))); un = np.abs(peak) >= 4
    cut = (np.diff(un.astype(int)) != 0) | (np.abs(np.diff(ridge)) > 8)
    seg = np.split(np.arange(len(nus)), np.where(cut)[0] + 1)
    for s in seg:
        if un[s[0]]:
            ax.plot(ridge[s], nus[s], "-o", color=c, lw=2, ms=4, zorder=3)
    ax.plot([], [], "-o", color=c, lw=2, ms=4, label=f"U₁ = {U:g} meV")
ax.set_xlim(-60, 0); ax.set_ylim(0, 4.05); ax.set_xlabel("f ridge below E_F (meV)"); ax.set_ylabel("filling ν")
ax.grid(axis="x", color=RULE, lw=0.8); ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=13, markerscale=1.6)
fig.tight_layout(); fig.savefig(OUT / "ridge_U.png", dpi=110); plt.close(fig)

# ---- 6. maps of the U scan
fig, axs = plt.subplots(1, 5, figsize=(18, 6), sharey=True)
for ax, U in zip(axs, UV):
    w, nus, A = Amap(load(u_dirs(U)))
    ax.pcolormesh(w, nus, A, cmap=CMAP_THEORY, norm=norm(A), shading="nearest")
    for a, b in PAPER_WIN:
        ax.plot([57, 57], [a, b], color=INK, lw=4, solid_capstyle="butt")
    ax.axvline(0, color=SLATE, lw=0.6, ls=":"); ax.set_title(f"U₁ = {U:g} meV", loc="left", fontsize=15, color=INK)
    ax.set_xlabel("ω − E_F (meV)"); ax.set_xticks([-40, -20, 0, 20, 40])
axs[0].set_ylabel("filling ν"); axs[0].set_ylim(-0.05, 4.05)
fig.tight_layout(); fig.savefig(OUT / "maps_U.png", dpi=110); plt.close(fig)

# ---- summary numbers for the slides
for name, (dirs, c) in VARIANTS.items():
    R = load(dirs); nus, peak, ridge = stats(R)
    off = [ridge[list(nus).index(n)] - np.interp(n, nup, ra) for n in (1.0, 2.2, 3.0, 3.2) if n in nus]
    print(f"{name:16s} conv {len(nus)}/{len(R)} holes {holes(R)} windows "
          f"{[(round(a + .05, 2), round(b - .05, 2)) for a, b in windows(R, .1)]} offsets {np.round(off, 1)}")
for U in UV:
    R = load(u_dirs(U)); nus, peak, ridge = stats(R)
    off = [ridge[list(nus).index(n)] - np.interp(n, nup, ra) for n in (1.0, 2.2, 3.0) if n in nus]
    print(f"U {U:5g} conv {len(nus)}/{len(R)} holes {holes(R)} windows "
          f"{[(round(a + .05, 2), round(b - .05, 2)) for a, b in windows(R, .1)]} offsets {np.round(off, 1)}")
for T, d in T_DIRS.items():
    R = load(d); print(f"T {T:5g} conv {len([r for r in R.values() if r is not None])}/{len(R)} holes {holes(R)} "
                       f"windows {[(round(a + .05, 2), round(b - .05, 2)) for a, b in windows(R, .1)]}")
