"""Fill the non-converged points of a finished sweep from their neighbours.

sweep.py seeds every point only from its left neighbour (smaller |nu|). The points that fail sit almost all on a
reset, where two solutions compete and the iteration hops between them. For each such point this script tries:
  1. "right": seed from the converged neighbour at larger |nu|;
  2. "avg":   seed from the average of both converged neighbours (Sigma, density matrix, mu, per-k dm).
Points are processed from large |nu| down, so a filled point can seed the next one.

The model is taken from the saved files (terms, U, T, grid), not from the environment. The original point is
moved to <dir>/unconverged/. If both seeds converge to different solutions, the one closer to the right
neighbour is kept as nu_*.npz and the other goes to <dir>/alt/; the spread between them is printed (hysteresis).
Each result records seed_from = right | avg.

uv run python src/fill.py runs/night/full_U62_T11.6 [--max-abs 3.35] [--maxit 150] [--dry]"""
import os, sys, argparse, shutil, time
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("--max-abs", type=float, default=9.0,
                help="only fill points with |nu| <= this (e.g. skip a top already redone elsewhere)")
ap.add_argument("--maxit", type=int, default=150); ap.add_argument("--dry", action="store_true")
a = ap.parse_args()
d = Path(a.dir)
files = {round(float(f.stem[3:]), 3): f for f in d.glob("nu_*.npz")}
R = {n: np.load(f, allow_pickle=True) for n, f in files.items()}
if not R:
    sys.exit(f"{d}: no points")
any_r = next(iter(R.values()))
terms = ",".join(str(t) for t in any_r["terms"]) if "terms" in any_r.files else ""
U = float(any_r["U"]) if "U" in any_r.files else 57.95
os.environ["IPT_TERMS"] = terms                      # thf reads these at import
os.environ["IPT_U"] = repr(U)
if "U2" in any_r.files:
    os.environ["IPT_U2"] = repr(float(any_r["U2"]))
if "params_json" in any_r.files and str(any_r["params_json"]):     # parameter set of the sweep (IPT_PARAMS)
    (d / "params.json").write_text(str(any_r["params_json"]))
    os.environ["IPT_PARAMS"] = str(d / "params.json")
else:
    os.environ.pop("IPT_PARAMS", None)
os.environ.setdefault("IPT_NPROC", "12")
sys.path.insert(0, str(Path(__file__).parent))
from dmft_ipt import solve                            # noqa: E402

T = float(any_r["T"]); sl = int(any_r["sample_len"]); eta = float(any_r["eta"])
wgrid = np.asarray(any_r["w"]); wmax, dw = float(wgrid[-1]), float(wgrid[1] - wgrid[0])
eta_s = float(any_r["eta_s"]) if "eta_s" in any_r.files else 0.0
nus = sorted(R, key=abs)
steps = np.diff(sorted(abs(n) for n in nus))
step = float(np.median(steps)) if len(steps) else 0.1
sign = -1 if min(nus) < 0 else 1
todo = sorted((n for n in nus if not bool(R[n]["converged"]) and abs(n) <= a.max_abs), key=abs, reverse=True)
print(f"{d}: terms={terms or 'none'} U={U} T={T}; to fill: {[f'{n:+.2f}' for n in todo]}", flush=True)
if a.dry or not todo:
    sys.exit(0)
(d / "unconverged").mkdir(exist_ok=True); (d / "alt").mkdir(exist_ok=True); (d / "fill").mkdir(exist_ok=True)


def Af(r):
    return -np.asarray(r["Gloc"])[:, 8:].imag.sum(1)


def conv(n):
    return n in R and bool(R[n]["converged"])


for nu in todo:
    t0 = time.time()
    up, lo = round(nu + sign * step, 3), round(nu - sign * step, 3)
    seeds = []
    if conv(up):
        seeds.append(("right", str(files[up])))
    if conv(up) and conv(lo):
        s1, s2 = R[up], R[lo]
        avg = dict(w=s1["w"], dm=0.5 * (s1["dm"] + s2["dm"]), sig=0.5 * (s1["sig"] + s2["sig"]),
                   mu=0.5 * (float(s1["mu"]) + float(s2["mu"])))
        if "dmk" in s1.files and "dmk" in s2.files:
            avg["dmk"] = 0.5 * (s1["dmk"] + s2["dmk"])
        p = d / "fill" / f"seed_avg_{nu:+.2f}.npz"
        np.savez(p, **avg)
        seeds.append(("avg", str(p)))
    if not seeds:
        print(f"nu {nu:+.2f}: no converged neighbour above, skipped", flush=True)
        continue
    got = []
    for tag, sp in seeds:
        try:
            r = solve(float(nu), T, sl, wmax, dw, seed=sp, maxit=a.maxit, verbose=False, mix=-1, eta=eta, eta_s=eta_s,
                      amix=(0.03, 0.15), rng_seed=2000 + len(got))
        except (FloatingPointError, ValueError, ZeroDivisionError, SystemError) as e:
            print(f"  nu {nu:+.2f} seed {tag}: failed {type(e).__name__}", flush=True)
            continue
        h = r["hist"][-1]
        print(f"  nu {nu:+.2f} seed {tag}: {'conv' if r['converged'] else 'not conv'} it {int(h[0])} "
              f"dSig {h[7]:.1e} mu {r['mu']:.2f}", flush=True)
        if r["converged"]:
            r["seed_from"] = tag
            got.append(r)
    if not got:
        print(f"nu {nu:+.2f}: still not converged [{time.time()-t0:.0f}s]", flush=True)
        continue
    ref = Af(R[up])
    got.sort(key=lambda r: np.abs(Af(r) - ref).max())     # closest to the right neighbour first
    shutil.move(str(files[nu]), d / "unconverged" / files[nu].name)
    np.savez(files[nu], **got[0])
    R[nu] = np.load(files[nu], allow_pickle=True)
    msg = f"nu {nu:+.2f}: filled from {got[0]['seed_from']}"
    if len(got) > 1:
        spread = np.abs(Af(got[0]) - Af(got[1])).max() / Af(got[0]).max()
        np.savez(d / "alt" / files[nu].name, **got[1])
        msg += f"; second solution from {got[1]['seed_from']} differs by {spread*100:.0f} % of the peak"
    print(msg + f" [{time.time()-t0:.0f}s]", flush=True)
