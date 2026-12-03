"""Paper reference for Fig. 4(a) of arXiv:2509.18256 (IPT, T = 10 K): f-ridge digitized from the embedded raster
ref/calugaru2509.18256_fig4a.png (same calibration as checks/overlay_fig4.py)."""
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def paper_ridge():
    """Returns (nu, ridge_away, pinned): f-ridge below -4 meV and whether the global f max sits at |w| < 4 meV."""
    im = np.asarray(Image.open(ROOT / "ref/calugaru2509.18256_fig4a.png")).astype(float)
    H, W, _ = im.shape
    blue = im[..., 2] - im[..., 0]
    wp = ((np.arange(W) + 0.5) / W * (530 - 219) + 219 - 376) / 2.017
    nup = (793 - ((np.arange(H) + 0.5) / H * (793 - 147) + 147)) / 143.75
    selp = np.abs(wp) <= 60
    rg = wp[selp][np.argmax(blue[:, selp], 1)]
    away = (wp < -4) & selp
    ra = wp[away][np.argmax(blue[:, away], 1)]
    o = np.argsort(nup)
    return nup[o], ra[o], (np.abs(rg) < 4)[o]


def our_ridge(r):
    w = r["w"]; Af = -r["Gloc"][:, 8:].imag.sum(1) / np.pi
    sel = np.abs(w) <= 60; aw = (w < -4) & sel
    return w[aw][np.argmax(Af[aw])], w[sel][np.argmax(Af[sel])]


def compare(nu, r):
    nup, ra, _ = paper_ridge()
    a, peak = our_ridge(r)
    p = float(np.interp(nu, nup, ra))
    return dict(ours=a, paper=p, diff=a - p, peak=peak)
