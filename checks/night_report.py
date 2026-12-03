"""Morning report for the overnight queue (scripts/night_2026-12-04.sh): Markdown to stdout, figures to out/.
For every run: converged points, time, pinned-at-E_F windows and the f-ridge offset vs Fig. 4(a) of 2509.18256;
mirror check of the full model (nu vs -nu); a panel of A_f(w, nu) maps for the U and T scan."""
import re, sys, subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "checks"))
from fig4ref import paper_ridge, our_ridge
from style import CMAP_THEORY, norm

NIGHT = ROOT / "runs/night"
REF = {"base (Gautam)": ROOT / "runs/terms/base_sweep", "+U2": ROOT / "runs/terms/u2_sweep",
       "full": ROOT / "runs/terms/full_sweep"}
PAPER_WIN = [(0.43, 0.75), (1.48, 1.88), (2.60, 2.87), (3.73, 3.77)]
CLEAN = [1.0, 1.2, 2.2, 3.0, 3.2]
nup, ra, _ = paper_ridge()


def load(d):
    R = {}
    for f in sorted(Path(d).glob("nu_*.npz")):
        R[round(float(f.stem[3:]), 2)] = np.load(f, allow_pickle=True)
    return R


def log_stats(d):
    p = Path(str(d) + ".log")
    if not p.exists():
        return None
    t = [int(x) for x in re.findall(r"\[(\d+)s\]", p.read_text())]
    return sum(t) / 60


def ridge(r):
    """our_ridge for nu >= 0; for nu < 0 mirror w -> -w so the result compares with Fig. 4 at |nu|."""
    if float(r["nu"]) >= 0:
        return our_ridge(r)
    return our_ridge({"w": -r["w"][::-1], "Gloc": r["Gloc"][::-1]})


def windows(R):
    nus = sorted((n for n in R if bool(R[n]["converged"])), key=abs)
    pin = [abs(ridge(R[n])[1]) < 4 for n in nus]
    out, cur = [], None
    for n, p in zip(nus, pin):
        a = abs(n)
        if p and cur is None: cur = [a, a]
        elif p: cur[1] = a
        elif cur is not None: out.append(tuple(cur)); cur = None
    if cur is not None: out.append(tuple(cur))
    return sorted(out)


def offsets(R, sign=1):
    o = {}
    for n in CLEAN:
        r = R.get(round(sign * n, 2))
        if r is not None and bool(r["converged"]):
            o[n] = ridge(r)[0] - float(np.interp(n, nup, ra))
    return o


def fmt_w(ws):
    return ", ".join(f"{a:.2f}–{b:.2f}" for a, b in ws) or "—"


rows = []
for name, d in list(REF.items()) + [(p.name, p) for p in sorted(NIGHT.iterdir()) if p.is_dir()]:
    R = load(d)
    if not R:
        continue
    any_r = next(iter(R.values()))
    U = float(any_r["U"]) if "U" in any_r.files else 57.95
    T = float(any_r["T"]); terms = ",".join(any_r["terms"]) if "terms" in any_r.files else ""
    neg = min(R) < 0
    nconv = sum(bool(r["converged"]) for r in R.values())
    rows.append(dict(name=name, d=d, R=R, U=U, T=T, terms=terms or "none", neg=neg, n=len(R), nconv=nconv,
                     notconv=[n for n, r in R.items() if not bool(r["converged"])], tmin=log_stats(d),
                     win=windows(R), off=offsets(R, -1 if neg else 1)))

print("# Overnight runs, 2026-12-04/05\n")
print(f"Paper Fig. 4(a) pinned windows: {fmt_w(PAPER_WIN)}. Offsets are f-ridge (ω < −4 meV) minus paper, meV; "
      "for ν < 0 runs |ν| is used. Reference runs from the evening are listed first.\n")
print("| run | terms | U₁ | T | converged | time, min | pinned windows (|ν|) | " + " | ".join(f"Δ@{n}" for n in CLEAN) + " |")
print("|---|---|---|---|---|---|---|" + "---|" * len(CLEAN))
for r in rows:
    nc = f"{r['nconv']}/{r['n']}" + (f" (not: {', '.join(f'{x:+.2f}' for x in sorted(r['notconv']))})" if r["notconv"] else "")
    t = f"{r['tmin']:.0f}" if r["tmin"] else "—"
    offs = " | ".join(f"{r['off'][n]:+.1f}" if n in r["off"] else "—" for n in CLEAN)
    print(f"| {r['name']} | {r['terms']} | {r['U']:.2f} | {r['T']:.1f} | {nc} | {t} | {fmt_w(r['win'])} | {offs} |")

# mirror check of the full model
pos, neg = load(REF["full"]), load(NIGHT / "full_neg")
if pos and neg:
    common = sorted(n for n in pos if n > 0 and round(-n, 2) in neg and bool(pos[n]["converged"]) and bool(neg[round(-n, 2)]["converged"]))
    dmu = [float(pos[n]["mu"]) + float(neg[round(-n, 2)]["mu"]) for n in common]
    dnf = [float(pos[n]["nf"]) + float(neg[round(-n, 2)]["nf"]) - 1 for n in common]
    dA = []
    for n in common:
        a = -pos[n]["Gloc"][:, 8:].imag.sum(1); b = -neg[round(-n, 2)]["Gloc"][:, 8:].imag.sum(1)[::-1]
        dA.append(np.abs(a - b).max() / a.max())
    print(f"\n## Mirror check, full model (ν ↔ −ν, {len(common)} pairs)\n")
    print(f"- max |μ(ν) + μ(−ν)| = {max(np.abs(dmu)):.2f} meV; max |n_f(ν) + n_f(−ν) − 1| = {max(np.abs(dnf)):.1e}")
    print(f"- A_f(ω, ν) vs A_f(−ω, −ν): median {np.median(dA)*100:.1f} %, max {max(dA)*100:.0f} % of the peak "
          f"(worst at ν = {common[int(np.argmax(dA))]:.1f})")

# overlays on Fig. 4 for the msz runs
for nm in ("msz_full_pos", "msz_base_pos", "full_pos_d005"):
    d = NIGHT / nm
    if d.exists():
        subprocess.run([sys.executable, str(ROOT / "checks/overlay_fig4.py"), str(d), str(ROOT / "runs/terms/_empty"),
                        f"_{nm}"], cwd=ROOT, capture_output=True)
        print(f"\nOverlay on Fig. 4: out/overlay_fig4_{nm}.png")

# panel of the U and T scan
scan = [r for r in rows if r["name"].startswith("full_U") or r["name"] == "full"]
if len(scan) > 1:
    scan.sort(key=lambda r: (r["T"], r["U"]))
    fig, axs = plt.subplots(1, len(scan), figsize=(3.2 * len(scan), 5), sharey=True)
    for ax, r in zip(np.atleast_1d(axs), scan):
        R = {n: x for n, x in r["R"].items() if n >= 0}
        nus = sorted(R); w = R[nus[0]]["w"]; sel = np.abs(w) <= 60
        A = np.array([-R[n]["Gloc"][:, 8:].imag.sum(1)[sel] / np.pi for n in nus])
        ax.pcolormesh(w[sel], nus, A, cmap=CMAP_THEORY, norm=norm(A), shading="nearest")
        ax.set_title(f"U₁ {r['U']:.1f}, T {r['T']:.0f} K", fontsize=9); ax.set_xlabel("ω − E_F (meV)")
        ax.axvline(0, color="grey", lw=0.5, ls=":")
    np.atleast_1d(axs)[0].set_ylabel("filling ν")
    fig.suptitle("Full THF model + IPT: f spectral weight A_f(ω, ν)", fontsize=10)
    fig.tight_layout(); fig.savefig(ROOT / "out/night_scan.png", dpi=120)
    print("\nScan panel: out/night_scan.png")
