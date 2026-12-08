"""Filling sweep (cascade): each point seeded with the previous converged solution.
python src/sweep.py --start 0 --stop 3.8 --step 0.2 --T 11.6 --sample_len 6 --dir runs/sweep_pos"""
import sys, argparse, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from dmft_ipt import solve

ap = argparse.ArgumentParser()
ap.add_argument("--start", type=float, default=0.0); ap.add_argument("--stop", type=float, default=3.8)
ap.add_argument("--step", type=float, default=0.2); ap.add_argument("--T", type=float, default=11.6)
ap.add_argument("--sample_len", type=int, default=6); ap.add_argument("--dir", required=True)
ap.add_argument("--seed"); ap.add_argument("--maxit", type=int, default=80)
ap.add_argument("--eta", type=float, default=0.25); ap.add_argument("--amin", type=float, default=0.05)
ap.add_argument("--amax", type=float, default=0.2); ap.add_argument("--eta_s", type=float, default=0.0)
ap.add_argument("--retries", type=int, default=2, help="extra attempts for a point that does not converge")
ap.add_argument("--maxit_try", type=int, default=100, help="iterations per attempt before a retry")
ap.add_argument("--wmax", type=float, default=300.0); ap.add_argument("--dw", type=float, default=0.25)
a = ap.parse_args()
d = Path(a.dir); d.mkdir(parents=True, exist_ok=True)
nus = np.round(np.arange(a.start, a.stop + 1e-9 * np.sign(a.step), a.step), 3)
seed = a.seed
for nu in nus:
    t = time.time()
    out = d / f"nu_{nu:+.2f}.npz"
    # Attempt 0 uses --maxit_try iterations; a non-converged point is retried from the same seed with a fresh
    # random-mixing stream and smaller mixing (the hard point nu=+1.8 converged this way every time by hand).
    # The last attempt gets the full --maxit. The best attempt (lowest dSig) is kept if none converges.
    best, n_att = None, a.retries + 1
    for att in range(n_att):
        amix = (a.amin, a.amax) if att == 0 else (a.amin * 0.6, a.amax * 0.75)
        it_max = a.maxit if att == n_att - 1 else min(a.maxit_try, a.maxit)
        try:
            r = solve(float(nu), a.T, a.sample_len, a.wmax, a.dw, seed=seed, maxit=it_max, verbose=False, mix=-1, eta=a.eta,
                      amix=amix, eta_s=a.eta_s, rng_seed=None if att == 0 else 1000 + att)
        except (FloatingPointError, ValueError, ZeroDivisionError, SystemError) as e:
            print(f"  nu {nu:+.2f}: attempt {att} failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
            continue
        r["attempt"] = att
        if best is None or r["hist"][-1][7] < best["hist"][-1][7]:
            best = r
        if r["converged"]:
            break
        print(f"  nu {nu:+.2f}: attempt {att} not converged (dSig {r['hist'][-1][7]:.1e})"
              + (", retrying" if att < n_att - 1 else ", giving up"), flush=True)
    if best is None:
        print(f"nu {nu:+.2f}: all attempts failed, stopping the sweep", flush=True)
        break
    r = best
    np.savez(out, **r)
    h = r["hist"][-1]
    print(f"nu {nu:+.2f}: {'conv' if r['converged'] else 'NOT conv'} it {int(h[0])} att {r['attempt']} mu {r['mu']:.2f} nf {r['nf']:.4f} "
          f"dSig {h[7]:.1e} [{time.time()-t:.0f}s]", flush=True)
    seed = str(out)
