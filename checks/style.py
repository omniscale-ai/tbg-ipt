"""Shared plot style. Colour coding of the project:
   theory (our IPT, other theory)  -> blue      (white -> mobility blue -> navy)
   pseudo-experiment               -> red       (cream -> diversity red -> burgundy)
   real experiment                 -> graphite  (off-white -> grey -> graphene black)
All on a light ground with a power-law norm (gamma 0.6). Energy on x, filling / gate on y."""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

CMAP_THEORY = LinearSegmentedColormap.from_list("theory_blue", ["#f7fafd", "#d5e4f5", "#008ce3", "#00204d"])
CMAP_PSEUDO = LinearSegmentedColormap.from_list("pseudo_red", ["#fdf9f6", "#f6cfc4", "#db4f3d", "#7a1c12"])
CMAP_EXP = LinearSegmentedColormap.from_list("exp_graphite", ["#fafaf8", "#d9d9d4", "#6e6e6a", "#0a0a0a"])
CMAP = CMAP_THEORY          # default for theory maps
GAMMA = 0.6


def norm(M, pct=99.5):
    return PowerNorm(GAMMA, 0, np.percentile(np.clip(M, 0, None), pct))
