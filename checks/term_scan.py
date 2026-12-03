"""Effect of the optional THF terms (env IPT_TERMS) on the f-ridge vs Fig. 4(a) of arXiv:2509.18256.
Recomputes nu = 1.0, 3.0, 3.4 at T = 10 K (as in the paper), sample_len 6, seeded from runs/T10 (baseline model).
python checks/term_scan.py TAG      (with IPT_TERMS set in the environment)"""
import sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "checks"))
from dmft_ipt import solve
from thf import TERMS
from fig4ref import compare

tag = sys.argv[1]
out = ROOT / "runs/terms" / tag; out.mkdir(parents=True, exist_ok=True)
print(f"terms = {sorted(TERMS) or 'none'}")
for nu in (1.0, 3.0, 3.4):
    seed = ROOT / f"runs/T10/nu_{nu:+.2f}.npz"
    t = time.time()
    r = solve(nu, T=10.0, sample_len=6, seed=str(seed), maxit=300, verbose=False, mix=-1, eta=0.25)
    np.savez(out / f"nu_{nu:+.2f}.npz", **r)
    c = compare(nu, r); b = compare(nu, np.load(seed))
    print(f"nu {nu:.1f}: conv {r['converged']} it {len(r['hist'])} mu {r['mu']:7.2f} nf {r['nf']:.4f} | "
          f"ridge ours {c['ours']:6.1f} paper {c['paper']:6.1f} diff {c['diff']:+5.1f} meV "
          f"(baseline diff {b['diff']:+5.1f}) | f max at {c['peak']:+.1f} [{time.time()-t:.0f}s]", flush=True)
