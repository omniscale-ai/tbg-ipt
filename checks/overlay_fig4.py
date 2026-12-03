"""Overlay our IPT cascade (runs/sweep_pos + runs/redo) with the f-band ridge digitized from Fig. 4(a) of
Calugaru et al., arXiv:2509.18256 (IPT, symmetric phase, T = 10 K). The figure raster (embedded image of panel (a))
is ref/calugaru2509.18256_fig4a.png; axis calibration from the vector axes of the rendered page (200 dpi).
Blue in that colour map = f weight; ridge = max of (B - R) per row.   python checks/overlay_fig4.py [POS_DIR REDO_DIR TAG]"""
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys_path = __import__("sys").path; sys_path.insert(0, str(Path(__file__).parent)); from style import CMAP, norm
from PIL import Image
import sys
DIRS = sys.argv[1:3] if len(sys.argv) > 2 else ["runs/sweep_pos", "runs/redo"]
TAG = sys.argv[3] if len(sys.argv) > 3 else ""

im = np.asarray(Image.open("ref/calugaru2509.18256_fig4a.png")).astype(float)
H, W, _ = im.shape
blue = im[..., 2] - im[..., 0]
wp = ((np.arange(W) + 0.5) / W * (530 - 219) + 219 - 376) / 2.017          # meV
nup = (793 - ((np.arange(H) + 0.5) / H * (793 - 147) + 147)) / 143.75
# paper ridge: global max of f weight per row (|w|<=60), and the max away from E_F (w < -4)
selp = np.abs(wp) <= 60
rg = wp[selp][np.argmax(blue[:, selp], 1)]
away = (wp < -4) & selp
ra = wp[away][np.argmax(blue[:, away], 1)]
pinned_p = np.abs(rg) < 4

R = {}
for d in DIRS:
    for f in Path(d).glob("nu_*.npz"):
        r = np.load(f)
        if bool(r["converged"]): R[round(float(f.stem[3:]), 2)] = r
nus = np.array(sorted(n for n in R if n >= 0)); w = R[nus[0]]["w"]
Af = np.array([-R[n]["Gloc"][:, 8:].imag.sum(1) / np.pi for n in nus])
sel = np.abs(w) <= 60
rg_o = np.array([w[sel][np.argmax(a[sel])] for a in Af])
aw = (w < -4) & sel
ra_o = np.array([w[aw][np.argmax(a[aw])] for a in Af])
pinned_o = np.abs(rg_o) < 4

# compare: windows where the f peak is pinned at E_F, and the away-ridge at common nu
def windows(nu, pin):
    out, cur = [], None
    for n, p in zip(nu, pin):
        if p and cur is None: cur = [n, n]
        elif p: cur[1] = n
        elif cur is not None: out.append(tuple(cur)); cur = None
    if cur is not None: out.append(tuple(cur))
    return out
o = np.argsort(nup)
wp_pin = windows(nup[o], pinned_p[o]); wo_pin = windows(nus, pinned_o)
print("pinned-at-E_F windows, paper:", [(round(a, 2), round(b, 2)) for a, b in wp_pin if b - a > 0.05 or a > 3.5])
print("pinned-at-E_F windows, ours :", [(round(a, 2), round(b, 2)) for a, b in wo_pin])
pap = np.interp(nus, nup[o], ra[o])
okm = ~pinned_o & (nus > 0.75) & (nus < 3.75)
for n, a, b in zip(nus[okm], ra_o[okm], pap[okm]): print(f"  nu {n:.1f}: ours {a:6.1f}  paper {b:6.1f}  diff {a-b:+5.1f} meV")
print(f"away-ridge: mean |diff| = {np.mean(np.abs(ra_o[okm]-pap[okm])):.1f} meV over {okm.sum()} points")

fig, ax = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
ax[0].imshow(im.astype(np.uint8), extent=[wp[0], wp[-1], nup[-1], nup[0]], aspect="auto")
ax[0].set_title("Călugăru et al. 2509.18256, Fig. 4(a): IPT, T = 10 K")
ax[1].pcolormesh(w[sel], nus, Af[:, sel], cmap=CMAP, shading="nearest", norm=norm(Af[:, sel]))
nk = len(R[nus[0]]["Gloc"]) and {6: 127, 9: 271, 3: 37}.get(int(R[nus[0]]["sample_len"]), "?")
ax[1].set_title(f"ours: THF + DMFT(IPT), T = 11.6 K, {nk} k")
for a in ax:
    a.plot(rg, nup, ".", ms=2.5, color="c" if a is ax[0] else "#b36b00", label="paper: f-peak (max)")
    a.plot(np.where(pinned_p, np.nan, ra), nup, ".", ms=2.5, color="lime" if a is ax[0] else "#f0a000", label="paper: f-ridge ω<−4")
    a.plot(rg_o, nus, "o", mfc="none", color="k", ms=6, label="ours: f-peak (max)")
    a.set_xlim(-60, 60); a.set_ylim(0, 4.0); a.axvline(0, color="grey", lw=0.5, ls=":")
    a.set_xlabel("ω − E_F (meV)")
    for k in range(1, 4): a.axhline(k, color="grey", lw=0.5, ls="--")
ax[0].set_ylabel("filling ν"); ax[0].legend(loc="lower left", fontsize=7)
fig.tight_layout(); out = Path(f"out/overlay_fig4{TAG}.png"); fig.savefig(out, dpi=130); print("saved", out)
