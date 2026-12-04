"""Old vs new points at the top of the cascade, before and after the atomic-saturation fix (check6).
For each nu: convergence, mu, n_f, f-peak / f-ridge (fig4ref.our_ridge, mirrored for nu < 0), the minority
atomic occupation h at the lattice mu (the fix acts only for h < ipt.SAT), and max |dA_f| / peak."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "checks"))
from fig4ref import our_ridge
from ipt import atomic, SAT
from thf import NF

PAIRS = {"full_pos": "runs/terms/full_sweep", "full_neg": "runs/night/full_neg", "base_pos": "runs/terms/base_sweep",
         "u2_pos": "runs/terms/u2_sweep", "full_T5": "runs/night/full_U57.95_T5"}


def ridge(r):
    if float(r["nu"]) >= 0:
        return our_ridge(r)
    return our_ridge({"w": -r["w"][::-1], "Gloc": r["Gloc"][::-1]})


def Af(r):
    return -r["Gloc"][:, 8:].imag.sum(1) / np.pi


for name, old in PAIRS.items():
    d = ROOT / "runs/atsat" / name
    if not d.exists():
        continue
    print(f"\n### {name} (old: {old})\n")
    print("| ν | h at μ | old conv | new conv | μ old → new | n_f old → new | ridge old → new | peak old → new | max ΔA_f |")
    print("|---|---|---|---|---|---|---|---|---|")
    for f in sorted(d.glob("nu_*.npz"), key=lambda p: abs(float(p.stem[3:]))):
        n = np.load(f, allow_pickle=True)
        o_f = ROOT / old / f.name
        o = np.load(o_f, allow_pickle=True) if o_f.exists() else None
        at = atomic(float(n["mu"]), float(n["beta"]), float(n["U"]), NF)
        h = min(at["n"], 1 - at["n"])
        rn = ridge(n)
        cn = "yes" if n["converged"] else "**no**"
        if o is None:
            print(f"| {float(n['nu']):+.2f} | {h:.0e} | — | {cn} | {float(n['mu']):.1f} | {float(n['nf']):.4f} | "
                  f"{rn[0]:.1f} | {rn[1]:.1f} | — |")
            continue
        ro = ridge(o)
        a, b = Af(o), Af(n)
        dA = np.abs(a - b).max() / a.max()
        co = "yes" if o["converged"] else "**no**"
        print(f"| {float(n['nu']):+.2f} | {h:.0e} | {co} | {cn} | {float(o['mu']):.1f} → {float(n['mu']):.1f} | "
              f"{float(o['nf']):.4f} → {float(n['nf']):.4f} | {ro[0]:.1f} → {rn[0]:.1f} | {ro[1]:.1f} → {rn[1]:.1f} | "
              f"{dA * 100:.1f} % |")
print(f"\nh < {SAT:g} means the new saturated branch of a^At/Σ^At was used at the final μ.")
