"""Export the hackathon grid and pseudo-experiments to the layout of the HF dataset omniscale-ai/cascade-hunters.

    uv run python scripts/export_hf.py --grid runs/grid --pseudo runs/pseudo_set --out ~/git/cascade-hunters-data
theory/ipt/<name>.npz (converged points, nu >= 0) + index.csv; pseudo/{dev,test}; dev answers in pseudo/dev/answers.csv,
test answers ONLY in <out>/../cascade-hunters-private/test_answers.csv (never in the dataset).
"""
import sys, json, csv, shutil, argparse, re
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pseudo_set import label


def export_grid(grid, out):
    d = out / "theory" / "ipt"; d.mkdir(parents=True, exist_ok=True)
    rows = []
    for g in sorted(p for p in grid.glob("th*") if p.is_dir()):
        R = []
        for f in sorted(g.glob("nu_*.npz"), key=lambda f: float(f.stem[3:])):
            r = np.load(f)
            if bool(r["converged"]):
                R.append(r)
        nu = np.array([float(r["nu"]) for r in R])
        w = R[0]["w"]
        G = np.array([r["Gloc"] for r in R])
        np.savez_compressed(d / f"{g.name}.npz", w=w, nu=nu,
            A_f=(-G[:, :, 8:].imag.sum(2) / np.pi).astype(np.float32),
            A_c=(-G[:, :, :8].imag.sum(2) / np.pi).astype(np.float32),
            sigma=np.array([r["sig"] for r in R]).astype(np.complex64),
            mu=np.array([float(r["mu"]) for r in R]), n_f=np.array([float(r["nf"]) for r in R]),
            T_K=float(R[0]["T"]), params_json=str(R[0]["params_json"]),
            solver="tbg-ipt: THF + single-site DMFT, real-axis modified IPT; mean field lmf (Hartree, W=(W1+W3)/2, V); no U2, t0=0")
        L = label(g.name)
        rows.append(dict(name=g.name, theta=L["theta"], eps=L["eps"], w0w1=L["w0w1"], xi_nm=L["xi_nm"],
                         T_K=float(R[0]["T"]), n_points=len(nu), nu_max=float(nu.max())))
    with open(d / "index.csv", "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=rows[0]); w_.writeheader(); w_.writerows(rows)
    print(f"theory/ipt: {len(rows)} cascades")


def export_pseudo(pseudo, out, private, n_dev_per_level, seed):
    rng = np.random.default_rng(seed)
    dev_rows, test_rows = [], []
    for lev_dir in sorted((pseudo / "public").iterdir()):
        ids = sorted(p.name for p in lev_dir.iterdir())
        dev = set(rng.choice(ids, n_dev_per_level, replace=False))
        for pid in ids:
            split = "dev" if pid in dev else "test"
            shutil.copytree(lev_dir / pid, out / "pseudo" / split / pid, dirs_exist_ok=True)
            t = json.loads((pseudo / "truth" / lev_dir.name / f"{pid}.json").read_text())
            row = dict(id=pid, level=t["level"], theta=t["theta"], eps=t["eps"], w0w1=t["w0w1"], cascade=t["cascade"],
                       profile=t["profile"])
            (dev_rows if split == "dev" else test_rows).append(row)
    for rows, path in ((dev_rows, out / "pseudo" / "dev" / "answers.csv"), (test_rows, private / "test_answers.csv")):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            w_ = csv.DictWriter(f, fieldnames=rows[0]); w_.writeheader(); w_.writerows(sorted(rows, key=lambda r: r["id"]))
    for t in (pseudo / "truth").glob("*/*.json"):       # full hidden truth (all parameters) for us
        (private / "truth" / t.parent.name).mkdir(parents=True, exist_ok=True)
        shutil.copy(t, private / "truth" / t.parent.name / t.name)
    print(f"pseudo: dev {len(dev_rows)} (with answers), test {len(test_rows)} (answers in {private})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="runs/grid"); ap.add_argument("--pseudo", default="runs/pseudo_set")
    ap.add_argument("--out", required=True); ap.add_argument("--n_dev", type=int, default=20); ap.add_argument("--seed", type=int, default=15)
    a = ap.parse_args()
    out = Path(a.out).expanduser(); private = out.parent / "cascade-hunters-private"
    export_grid(Path(a.grid), out)
    export_pseudo(Path(a.pseudo), out, private, a.n_dev, a.seed)
