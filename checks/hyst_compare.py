"""2026-12-05 runs: (a) hysteresis, full model swept up (runs/terms/full_sweep + runs/atsat/full_pos) vs down from
nu = 4 (runs/hyst/full_down); (b) U2 = 2.329 (runs/hyst/full_U2b) vs 2.239 (the same upward full model).
Prints per-nu tables and pinned windows; writes out/hyst_windows.png (windows of up, down, U2 = 2.329, paper).
Pinned = global f maximum within 4 meV of E_F (fig4ref.our_ridge); ridge = f maximum below -4 meV."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "checks"))
from fig4ref import paper_ridge, our_ridge

PAPER_WIN = [(0.43, 0.75), (1.48, 1.88), (2.60, 2.87), (3.73, 3.77)]
nup, ra, _ = paper_ridge()


def load(*dirs):
    R = {}
    for d in dirs:
        for f in (ROOT / d).glob("nu_*.npz"):
            n = round(float(f.stem[3:]), 2)
            r = np.load(f, allow_pickle=True)
            R[n] = r if bool(r["converged"]) else R.get(n)
    return dict(sorted((k, v) for k, v in R.items()))


def windows(R):
    out, cur = [], None
    for n in sorted(k for k, v in R.items() if v is not None):
        p = abs(our_ridge(R[n])[1]) < 4
        if p and cur is None: cur = [n, n]
        elif p: cur[1] = n
        elif cur is not None: out.append(tuple(cur)); cur = None
    if cur is not None: out.append(tuple(cur))
    return out


def fmt(ws):
    return ", ".join(f"{a:.1f}–{b:.1f}" for a, b in ws) or "—"


UP = load("runs/terms/full_sweep", "runs/atsat/full_pos")
DOWN = load("runs/hyst/full_down")
U2B = load("runs/hyst/full_U2b")

print("## Hysteresis: full model, up vs down\n")
print(f"windows up:   {fmt(windows(UP))}\nwindows down: {fmt(windows(DOWN))}\npaper:        {fmt(PAPER_WIN)}\n")
print("| ν | up: peak / ridge | down: peak / ridge | μ up → down | n_f up → down | max ΔA_f |")
print("|---|---|---|---|---|---|")
for n in sorted(set(UP) | set(DOWN)):
    u, d = UP.get(n), DOWN.get(n)
    cu = f"{our_ridge(u)[1]:+.1f} / {our_ridge(u)[0]:.1f}" if u is not None else "not conv"
    cd = f"{our_ridge(d)[1]:+.1f} / {our_ridge(d)[0]:.1f}" if d is not None else "not conv"
    if u is not None and d is not None:
        a, b = -u["Gloc"][:, 8:].imag.sum(1), -d["Gloc"][:, 8:].imag.sum(1)
        dA = f"{np.abs(a - b).max() / a.max() * 100:.0f} %"
        mu = f"{float(u['mu']):.1f} → {float(d['mu']):.1f}"; nf = f"{float(u['nf']):.4f} → {float(d['nf']):.4f}"
    else:
        dA = mu = nf = "—"
    print(f"| {n:.1f} | {cu} | {cd} | {mu} | {nf} | {dA} |")

print("\n## U2 = 2.329 vs 2.239 (full model, upward)\n")
print(f"windows 2.239: {fmt(windows(UP))}\nwindows 2.329: {fmt(windows(U2B))}\n")
print("| ν | ridge 2.239 − paper | ridge 2.329 − paper | n_f 2.239 → 2.329 |")
print("|---|---|---|---|")
for n in (0.2, 1.0, 1.2, 2.2, 3.0, 3.2):
    u, v = UP.get(n), U2B.get(n)
    if u is None or v is None:
        continue
    p = float(np.interp(n, nup, ra))
    print(f"| {n:.1f} | {our_ridge(u)[0] - p:+.1f} | {our_ridge(v)[0] - p:+.1f} | {float(u['nf']):.4f} → {float(v['nf']):.4f} |")
print(f"\nnot converged: up {[n for n, v in UP.items() if v is None]}, down {[n for n, v in DOWN.items() if v is None]}, "
      f"U2=2.329 {[n for n, v in U2B.items() if v is None]}")

fig, ax = plt.subplots(figsize=(13, 3.6))
rows = [("Paper, Fig. 4(a)", PAPER_WIN, "#1a2433"), ("Full, sweep up", windows(UP), "#00a987"),
        ("Full, sweep down", [(a - .05, b + .05) for a, b in windows(DOWN)], "#008ce3"),
        ("Full, U2 = 2.329", [(a - .05, b + .05) for a, b in windows(U2B)], "#c98a00")]
rows[1] = (rows[1][0], [(a - .05, b + .05) for a, b in rows[1][1]], rows[1][2])
for i, (lab, ws, c) in enumerate(rows):
    y = len(rows) - 1 - i
    for a, b in ws:
        ax.add_patch(plt.Rectangle((a, y - .3), b - a, .6, color=c, lw=0))
for a, b in PAPER_WIN:
    ax.axvspan(a, b, color="#1a2433", alpha=.07, lw=0)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
ax.set_xlim(0, 4.05); ax.set_ylim(-.7, len(rows) - .3); ax.set_xlabel("filling ν")
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(ROOT / "out/hyst_windows.png", dpi=110)
print("\nfigure: out/hyst_windows.png")
