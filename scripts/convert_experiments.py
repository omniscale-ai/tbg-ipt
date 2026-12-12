#!/usr/bin/env python3
"""Convert five CC BY 4.0 experimental MATBG datasets into the Cascade Hunters hackathon format.

Output: <out>/<id>/{<panel>.npz, meta.json, README.md} for id in
wong2020, oh2021, choi2021natphys, hu2025, zhang2026.

dI/dV maps use the keys bias (mV, increasing), gate (V, increasing), didv (n_bias, n_gate), optional current (nA).
Other data use self-explanatory keys; units are in meta.json.

Only format conversion: unit conversion, axis sorting, regridding of triplet lists onto their own (complete)
grid. No smoothing, interpolation, normalisation or background removal.

Sources are read only. The Choi et al. zip (601 raw Nanonis .dat files) must be unpacked into a new empty
directory passed as --choi-dir (or it is extracted there with zipfile if the directory is empty/missing).
The files are parsed as plain text; no code from any archive is executed.

The xlsx Source Data of Zhang et al. are read with a minimal stdlib (zipfile + xml) reader.

Usage:
  python -I convert_experiments.py --choi-dir <dir> [--out ~/git/cascade-hunters-data/experiment] [--png-dir <dir>]
--png-dir re-reads the written npz files and plots every panel for a visual check (not part of the dataset).
"""
import argparse
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HOME = Path.home()
SRC = HOME / "git/tbg-hackathon/data/exp_sources"
WONG = SRC / "P05_Wong2020/zenodo_3653524"
OH = SRC / "P09_Oh2021/zenodo_5722484"
CHOI_ZIP = SRC / "P08_Choi2021NatPhys/zenodo_5173159_Fig4a.zip"
HU = SRC / "T06_Hu2025/zenodo_17066806"
ZHANG = HOME / "git/tbg-ipt/ref/zhang2026_planar"

LICENCE = "CC BY 4.0"
LICENCE_URL = "https://creativecommons.org/licenses/by/4.0/"
GRID = np.array([1.00, 1.02, 1.04, 1.06, 1.08, 1.10])


def grid_hypothesis(theta):
    """Nearest nominal grid angle; exact ties (e.g. 1.05, 1.09) go to the even step (round-half-even on 0.02)."""
    d = np.abs(GRID - theta)
    cand = GRID[np.isclose(d, d.min(), atol=1e-9)]
    pick = cand[0] if cand.size == 1 else cand[np.argmin([round(x / 0.02) % 2 for x in cand])]
    note = "hypothesis, not an answer"
    if cand.size > 1:
        note += f"; {theta:.2f} deg is equidistant from {cand[0]:.2f} and {cand[1]:.2f}, picked by round-half-even"
    return {"theta": float(round(pick, 2)), "eps": None, "note": note}


def sort_map(bias, gate, *maps):
    ib, ig = np.argsort(bias), np.argsort(gate)
    return (bias[ib], gate[ig]) + tuple(m[np.ix_(ib, ig)] for m in maps)


def describe_arrays(d):
    out = {}
    for k, v in d.items():
        v = np.asarray(v)
        e = {"shape": list(v.shape)}
        if v.size and np.issubdtype(v.dtype, np.number):
            e["min"] = float(np.nanmin(v)); e["max"] = float(np.nanmax(v))
            if np.isnan(v).any():
                e["n_nan"] = int(np.isnan(v).sum())
        out[k] = e
    return out


def write_dataset(out, ds_id, meta, panels, readme):
    d = out / ds_id
    d.mkdir(parents=True, exist_ok=True)
    for name, arrays in panels.items():
        np.savez_compressed(d / f"{name}.npz", **arrays)
        meta["panels"][name]["file"] = f"{name}.npz"
        meta["panels"][name]["arrays"] = describe_arrays(arrays)
    (d / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    (d / "README.md").write_text(readme.strip() + "\n")
    print(f"{ds_id}: " + ", ".join(f"{n} {{{', '.join(f'{k}{list(np.shape(v))}' for k, v in a.items())}}}"
                                   for n, a in panels.items()))


def readme_text(title, citation, doi, data_ref, panels_line, changes, extra=""):
    return f"""# {title}

{panels_line}

- Paper: {citation} https://doi.org/{doi}
- Data: {data_ref}
- Licence: {LICENCE} ({LICENCE_URL}). Cite the paper and the data source when you use or pass on these files.
- Changes: {changes}
{extra}
Units, setpoints, twist angle, temperature and the gate-to-filling calibration are in `meta.json`.
"""


# ---------------------------------------------------------------- Wong 2020
def convert_wong(out):
    panels, pm = {}, {}
    cal1 = {"source": "read off the nu tick labels (3..-3) on the right axis of Fig. 1d of the paper, linear fit; "
                      "nu = +-4 extrapolated; reading accuracy about +-0.5 V",
            "V_g_nu_minus4": -37.2, "V_g_nu_plus4": 38.6, "V_g_cnp": 0.7, "V_per_nu": 9.48}
    for res in ("low", "high"):
        b = np.loadtxt(WONG / f"fig_1_bias_{res}_res") * 1e3          # V -> mV
        g = np.loadtxt(WONG / f"fig_1_gate_{res}_res")                # V
        didv = np.loadtxt(WONG / f"fig_1_didv_{res}_res")             # nS
        cur = np.loadtxt(WONG / f"fig_1_current_{res}_res") * 1e9     # A -> nA
        assert didv.shape == cur.shape == (b.size, g.size)
        b, g, didv, cur = sort_map(b, g, didv, cur)
        name = f"fig1c_{res}_res"
        panels[name] = dict(bias=b, gate=g, didv=didv, current=cur)
        pm[name] = {
            "description": f"Fig. 1c: dI/dV(V_b, V_g) at the centre of an AA site, Device A ({res}-resolution file of "
                           "the Zenodo record" + ("; full gate range" if res == "low" else
                                                   "; gate -40..+2.6 V only, hole side") + ")",
            "source_files": [f"fig_1_{q}_{res}_res" for q in ("bias", "gate", "didv", "current")],
            "twist_angle_deg": 1.06, "site": "AA", "field_T": 0, "temperature_K": "approx. 6",
            "setpoint": "V_b = -100 mV, I = 1 nA (initial tunnelling parameters)",
            "lockin": "4.121 kHz, V_rms = 1 mV",
            "units": {"bias": "mV", "gate": "V", "didv": "nS", "current": "nA"},
            "gate_to_filling": cal1}
    cal3 = {"source": "read off the nu tick labels (-4..4) of the top axis of Fig. 3c against its V_g axis, linear fit; "
                      "reading accuracy about +-0.5 V",
            "V_g_nu_minus4": -40.2, "V_g_nu_plus4": 38.0, "V_g_cnp": -1.1, "V_per_nu": 9.79}
    for p, B, sp in (("a", 0, "V_b = 100 mV, I = 1 nA"), ("b", 9, "V_b = -100 mV, I = 0.6 nA")):
        b = np.loadtxt(WONG / f"fig_3{p}_bias") * 1e3
        g = np.loadtxt(WONG / f"fig_3{p}_gate")
        didv = np.loadtxt(WONG / f"fig_3{p}_didv")
        assert didv.shape == (b.size, g.size)
        b, g, didv = sort_map(b, g, didv)
        name = f"fig3{p}"
        panels[name] = dict(bias=b, gate=g, didv=didv)
        pm[name] = {
            "description": f"Fig. 3{p}: dI/dV(V_b, V_g) at the centre of an AB site, Device B, B_perp = {B} T "
                           "(remote-band onsets track mu(nu))",
            "source_files": [f"fig_3{p}_{q}" for q in ("bias", "gate", "didv")],
            "twist_angle_deg": 1.05, "heterostrain_percent": 0.2, "site": "AB", "field_T": B,
            "temperature_K": "approx. 6", "setpoint": sp + " (initial tunnelling parameters)",
            "lockin": "4.121 kHz, V_rms = 0.6 mV",
            "units": {"bias": "mV", "gate": "V", "didv": "nS"},
            "gate_to_filling": cal3,
            "nominal_grid_point_hypothesis": grid_hypothesis(1.05)}
    meta = {
        "id": "wong2020",
        "paper": "D. Wong, K. P. Nuckolls, M. Oh, B. Lian, Y. Xie, S. Jeon, K. Watanabe, T. Taniguchi, B. A. Bernevig "
                 "and A. Yazdani, Cascade of electronic transitions in magic-angle twisted bilayer graphene, "
                 "Nature 582, 198-202 (2020)",
        "doi": "10.1038/s41586-020-2339-0",
        "data_doi": "10.5281/zenodo.3653524",
        "data_url": "https://doi.org/10.5281/zenodo.3653524",
        "licence": LICENCE, "licence_url": LICENCE_URL,
        "changes": "plain-text matrices converted to npz; bias V -> mV, current A -> nA; bias and gate axes sorted "
                   "increasing (source gate axes are stored descending for fig_1 low_res and fig_3); no other "
                   "processing. Only Fig. 1c (low/high res) and Fig. 3a,b were converted.",
        "layout": "maps are (n_bias, n_gate)",
        "notes": ["Fig. 1 and Fig. 3 come from different devices (A: 1.06 deg, B: 1.05 deg, 0.2% heterostrain).",
                  "Gate-to-filling calibrations were read from the figure tick labels, not stated as numbers in the "
                  "paper; tip-induced gating shifts features with bias."],
        "nominal_grid_point_hypothesis": grid_hypothesis(1.06),
        "panels": pm}
    readme = readme_text(
        "Wong et al. 2020: cascade of transitions, STM dI/dV(V_b, V_g)",
        meta["paper"], meta["doi"], "Zenodo https://doi.org/10.5281/zenodo.3653524",
        "Panels: `fig1c_low_res.npz`, `fig1c_high_res.npz` (AA site, 1.06 deg, ~6 K; the main cascade map) and "
        "`fig3a.npz`, `fig3b.npz` (AB site, 1.05 deg, 0 T / 9 T). Keys: bias (mV), gate (V), didv (nS), current (nA, "
        "Fig. 1 only); maps are (n_bias, n_gate).",
        meta["changes"])
    write_dataset(out, "wong2020", meta, panels, readme)


# ---------------------------------------------------------------- Oh 2021
def load_triplets(path):
    """(V_s [V], V_g [V], dI/dV) rows -> complete regular grid, asserted."""
    a = np.loadtxt(path)
    b = np.unique(np.round(a[:, 0] * 1e3, 4)); g = np.unique(np.round(a[:, 1], 4))
    assert a.shape[0] == b.size * g.size, "grid not complete"
    M = np.full((b.size, g.size), np.nan)
    M[np.searchsorted(b, np.round(a[:, 0] * 1e3, 4)), np.searchsorted(g, np.round(a[:, 1], 4))] = a[:, 2]
    assert not np.isnan(M).any()
    return b, g, M


def convert_oh(out):
    cal = {"source": "nu tick labels (-4..+4) on the right axis of Fig. 1c of the paper, measured on a 300-dpi render "
                     "(tbg-cartoon checks/check11_p09.py), linear fit; agrees within 0.01 nu with the nu = +-4 "
                     "discontinuities in the data",
           "V_g_nu_minus4": -44.9, "V_g_nu_plus4": 52.0, "V_g_cnp": 3.5, "V_per_nu": 12.12}
    panels, pm = {}, {}
    common = {"twist_angle_deg": 1.13, "heterostrain_percent": 0.4, "site": "AA", "field_T": 0,
              "units": {"bias": "mV", "gate": "V", "didv": "arbitrary (as stored)"}}
    for f, desc, T, sp, li in (
            ("fig1c", "Fig. 1c: dI/dV(V_s, V_g) at the centre of an AA site, Device A, full flat-band range",
             0.25, "V_s = -80 mV, I = 0.8 nA", "1262.7 Hz, V_rms = 0.5 mV"),
            ("fig1d", "Fig. 1d: higher-resolution dI/dV(V_s, V_g), Device A, V_g -40..-20 V (nu ~ -2..-3: "
                      "correlated insulator and superconducting gap)",
             0.20, "V_s = -80 mV, I = 1.8 nA", "1262.7 Hz, V_rms = 0.15 mV")):
        b, g, M = load_triplets(OH / f)
        panels[f] = dict(bias=b, gate=g, didv=M)
        pm[f] = dict(description=desc, source_files=[f], temperature_K=T, setpoint=sp, lockin=li,
                     gate_to_filling=cal | ({"note": "Fig. 1d is the same device and gate as Fig. 1c; calibration "
                                                     "of Fig. 1c applied"} if f == "fig1d" else {}),
                     **common)
    meta = {
        "id": "oh2021",
        "paper": "M. Oh, K. P. Nuckolls, D. Wong, R. L. Lee, X. Liu, K. Watanabe, T. Taniguchi and A. Yazdani, "
                 "Evidence for unconventional superconductivity in twisted bilayer graphene, "
                 "Nature 600, 240-245 (2021)",
        "doi": "10.1038/s41586-021-04121-x",
        "data_doi": "10.5281/zenodo.5722484",
        "data_url": "https://doi.org/10.5281/zenodo.5722484",
        "licence": LICENCE, "licence_url": LICENCE_URL,
        "changes": "(V_s, V_g, dI/dV) triplet lists rearranged onto their complete regular grid (every grid point "
                   "present once, no interpolation); V_s V -> mV; axes sorted increasing; no other processing. "
                   "Only Fig. 1c and 1d converted (superconducting-gap fits skipped).",
        "layout": "maps are (n_bias, n_gate); 'bias' is the sample bias V_s",
        "notes": ["dI/dV units are not stated in the Zenodo files. The stored values are about 30x smaller than "
                  "the nS colour scales of Fig. 1c,d; treat them as proportional to dI/dV.",
                  "Setpoint, lock-in and temperature from the acquisition table in the Supplementary Information."],
        "nominal_grid_point_hypothesis": grid_hypothesis(1.13),
        "panels": pm}
    readme = readme_text(
        "Oh et al. 2021: STM dI/dV(V_s, V_g) on an AA site at 1.13 deg, 0.2-0.25 K",
        meta["paper"], meta["doi"], "Zenodo https://doi.org/10.5281/zenodo.5722484",
        "Panels: `fig1c.npz` (cascade map, V_g -50..60 V, V_s +-40 mV) and `fig1d.npz` (high resolution near "
        "nu = -2..-3). Keys: bias (mV), gate (V), didv (arbitrary units as stored); maps are (n_bias, n_gate).",
        meta["changes"])
    write_dataset(out, "oh2021", meta, panels, readme)


# ---------------------------------------------------------------- Choi 2021 Nat. Phys.
def read_nanonis_dat(path):
    lines = path.read_text(errors="replace").splitlines()
    i = lines.index("[DATA]")
    hdr = {}
    for l in lines[:i]:
        p = l.split("\t")
        if len(p) >= 2:
            hdr[p[0]] = p[1]
    cols = lines[i + 1].split("\t")
    cols = [c for c in cols if c]
    data = np.array([[float(x) for x in l.split("\t") if x != ""] for l in lines[i + 2:] if l.strip()])
    return hdr, {c: data[:, k] for k, c in enumerate(cols)}


def convert_choi(out, choi_dir):
    choi_dir = Path(choi_dir)
    if not choi_dir.exists() or not any(choi_dir.iterdir()):
        choi_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(CHOI_ZIP) as z:
            z.extractall(choi_dir)
    files = sorted(choi_dir.rglob("*.dat"))
    assert len(files) == 601, len(files)
    gates, Y, X, I, bias0 = [], [], [], [], None
    hdr0 = None
    for f in files:
        hdr, c = read_nanonis_dat(f)
        g = np.unique(c["Output 2 (V)"])
        assert g.size == 1
        b = c["Bias (V)"] * 1e3
        if bias0 is None:
            bias0, hdr0 = b, hdr
        assert np.allclose(b, bias0)
        for key in ("Lock-in>Amplitude", "Lock-in>Frequency (Hz)", "Z-Controller>Setpoint", "Bias>Bias (V)"):
            assert hdr[key] == hdr0[key], (f, key)
        gates.append(g[0]); Y.append(c["LI Demod 1 Y (A)"]); X.append(c["LI Demod 1 X (A)"])
        I.append(c["Current (A)"])
    gate = np.array(gates)
    Y = np.array(Y).T * 1e12; X = np.array(X).T * 1e12; I = np.array(I).T * 1e9    # (n_bias, n_gate); pA, pA, nA
    assert np.unique(gate).size == gate.size
    bias, gate, Y, X, I = sort_map(bias0, gate, Y, X, I)
    # which lock-in channel carries dI/dV: correlate with the numerical derivative of the current
    num = np.gradient(I, bias, axis=0)
    cy = np.median([np.corrcoef(num[:, j], Y[:, j])[0, 1] for j in range(gate.size)])
    cx = np.median([np.corrcoef(num[:, j], X[:, j])[0, 1] for j in range(gate.size)])
    print(f"choi: median corr(dI/dV numerical, LI Y) = {cy:.2f}, (.., LI X) = {cx:.2f}")
    panels = {"fig4a": dict(bias=bias, gate=gate, didv=Y, current=I, lockin_x=X)}
    cal = {"source": "read off the nu tick labels (-4..4) on the right axis of Fig. 4a (arXiv:2102.02209 v1 render, "
                     "400 dpi) against its V_Gate axis; linear fit, label residuals < 0.01 V; reading accuracy "
                     "about +-0.05 V",
           "V_g_nu_minus4": -4.88, "V_g_nu_plus4": 5.41, "V_g_cnp": 0.27, "V_per_nu": 1.287,
           "note": "the authors assign filling from Landau fans (SI section 2)"}
    pm = {"fig4a": {
        "description": "Fig. 4a: point spectra dI/dV(V_Bias) as a function of V_Gate, B = 0, one Nanonis file per "
                       "gate value (601 files, V_Gate -6..6 V in 0.02 V steps)",
        "source_files": ["Fig4/Fig4a/20201113_2K_n3_001.dat ... _601.dat (zenodo_5173159, data.zip)"],
        "twist_angle_deg": 1.06, "site": "AB (Fig. 4a label)", "field_T": 0,
        "temperature_K": 0.4,
        "temperature_note": "Fig. 4a label T = 400 mK; the file names contain '2K' (session name)",
        "substrate": "WSe2 (graphite gate)",
        "setpoint": "V_Bias = 100 mV, I = 1 nA (file headers: Bias 100E-3 V, Z-Controller setpoint 1E-9 A)",
        "lockin": f"{hdr0['Lock-in>Frequency (Hz)']} Hz, amplitude {hdr0['Lock-in>Amplitude']} V "
                  "(Nanonis 'Lock-in>Amplitude'), 2 sweeps averaged per file",
        "units": {"bias": "mV", "gate": "V", "didv": "pA (lock-in output, channel 'LI Demod 1 Y (A)')",
                  "current": "nA", "lockin_x": "pA (channel 'LI Demod 1 X (A)')"},
        "didv_note": "didv is the raw lock-in current. pA / 1 mV modulation = nS, so the numbers are approximately "
                     "nS up to the RMS/peak convention of the modulation. The signal is in the Y channel (the "
                     "reference phase was not set to put it in X): median correlation with the numerical dI/dV of "
                     f"the current is {cy:.2f} for Y and {cx:.2f} for X. The X channel is kept as lockin_x.",
        "gate_to_filling": cal}}
    meta = {
        "id": "choi2021natphys",
        "paper": "Y. Choi, H. Kim, C. Lewandowski, Y. Peng, A. Thomson, R. Polski, Y. Zhang, K. Watanabe, "
                 "T. Taniguchi, J. Alicea and S. Nadj-Perge, Interaction-driven band flattening and correlated "
                 "phases in twisted bilayer graphene, Nat. Phys. 17, 1375-1381 (2021)",
        "doi": "10.1038/s41567-021-01359-0",
        "data_doi": "10.5281/zenodo.5173159",
        "data_url": "https://zenodo.org/record/5173159",
        "licence": LICENCE, "licence_url": LICENCE_URL,
        "changes": "601 raw Nanonis point-spectrum files of Fig. 4a assembled into one map (one column per file, "
                   "gate from the 'Output 2 (V)' column); bias V -> mV, current A -> nA, lock-in A -> pA; axes "
                   "sorted increasing; no other processing.",
        "layout": "maps are (n_bias, n_gate)",
        "nominal_grid_point_hypothesis": grid_hypothesis(1.06),
        "panels": pm}
    readme = readme_text(
        "Choi et al. 2021 (Nat. Phys.): STM point spectra vs gate at 1.06 deg, 0.4 K",
        meta["paper"], meta["doi"], "Zenodo https://zenodo.org/record/5173159 (folder Fig4/Fig4a of data.zip)",
        "Panel: `fig4a.npz`. Keys: bias (mV, +-100), gate (V, -6..6), didv (lock-in Y output in pA, ~nS), "
        "current (nA), lockin_x (pA); maps are (n_bias, n_gate). Sample on WSe2 with a graphite gate.",
        meta["changes"])
    write_dataset(out, "choi2021natphys", meta, panels, readme)


# ---------------------------------------------------------------- Hu 2025
def convert_hu(out):
    A = np.loadtxt(HU / "1c.dat")
    E = A[1:, 0]; vg = A[0, 1:]; R = A[1:, 1:]
    nu = (vg - 0.02) / 1.34 * 0.8704 / 2.77 * 4           # script/figure_1c.m
    ie, ig = np.argsort(E), np.argsort(vg)
    E, vg, nu, R = E[ie], vg[ig], nu[ig], R[np.ix_(ie, ig)]
    panels = {"fig1c": dict(photon_energy_eV=E, gate=vg, nu=nu, dR_over_R0=R)}
    pm = {"fig1c": {
        "description": "Data file 1c.dat behind Fig. 1c: reflectance contrast of the WSe2 sensor vs photon energy "
                       "and gate voltage (the 2s Rydberg exciton region). The 2s resonance energy shows a sawtooth vs "
                       "filling, a proxy for the electronic compressibility of the TBG. This is NOT dI/dV.",
        "source_files": ["1c.dat"],
        "twist_angle_deg": 1.09, "field_T": 0, "temperature_K": 1.7,
        "device": "TBG on monolayer WSe2 sensor, hBN/graphite dual gates",
        "setpoint": None, "lockin": None,
        "units": {"photon_energy_eV": "eV", "gate": "V", "nu": "moire filling factor",
                  "dR_over_R0": "dimensionless reflectance contrast (R - R0)/R0 (per Methods; not labelled in the "
                                "file)"},
        "layout": "dR_over_R0 is (n_energy, n_gate)",
        "gate_to_filling": {"source": "script/figure_1c.m of the Zenodo record: nu = (V_g - 0.02)/1.34*0.8704/2.77*4",
                            "V_g_nu_minus4": -4.24, "V_g_nu_plus4": 4.28, "V_g_cnp": 0.02, "V_per_nu": 1.066,
                            "note": "n_s = 2.77e12 cm^-2 at nu = 4; density calibrated from Landau levels (Methods)"},
        "how_fig1c_is_derived": "The published Fig. 1c (Delta E vs nu) is obtained by script/figure_1c.m: subtract "
                                "row/column means and a smooth background, differentiate in energy, find the 2s "
                                "peak per gate value, and re-centre on a smoothed baseline. This was NOT done here; "
                                "the file holds the map before that processing."}}
    meta = {
        "id": "hu2025",
        "paper": "Q. Hu, S. Liang, X. Li, H. Shi, X. Dai and Y. Xu, Link between cascade phenomenon and correlated "
                 "Chern insulators in magic-angle twisted bilayer graphene, Nat. Commun. 16, 9516 (2025)",
        "doi": "10.1038/s41467-025-64520-w",
        "data_doi": "10.5281/zenodo.17066806",
        "data_url": "https://doi.org/10.5281/zenodo.17066806",
        "licence": LICENCE, "licence_url": LICENCE_URL,
        "licence_note": "data: CC BY 4.0 (Zenodo record); the article itself is CC BY-NC-ND 4.0",
        "changes": "text matrix (row 1 = V_g, column 1 = photon energy) converted to npz; energy axis sorted "
                   "increasing (stored descending); filling nu added from the authors' plotting-script formula; "
                   "no other processing.",
        "nominal_grid_point_hypothesis": grid_hypothesis(1.09),
        "panels": pm}
    readme = readme_text(
        "Hu et al. 2025: optical compressibility proxy (2s exciton sensing) vs filling at 1.09 deg",
        meta["paper"], meta["doi"], "Zenodo https://doi.org/10.5281/zenodo.17066806 (file 1c.dat)",
        "Panel: `fig1c.npz` with photon_energy_eV, gate (V), nu, dR_over_R0 (n_energy, n_gate). The sawtooth of "
        "the WSe2 2s exciton line vs nu (around 1.75-1.79 eV) tracks the TBG compressibility. Not dI/dV.",
        meta["changes"])
    write_dataset(out, "hu2025", meta, panels, readme)


# ---------------------------------------------------------------- Zhang 2026
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def read_xlsx(path):
    """{sheet: 2D float array (NaN for empty/non-numeric)} using only zipfile + xml."""
    z = zipfile.ZipFile(path)
    ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
            ss.append("".join(t.text or "" for t in si.iter("{%s}t" % NS["m"])))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rmap = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    out = {}
    for sh in wb.find("m:sheets", NS):
        tgt = rmap[sh.get("{%s}id" % NS["r"])].lstrip("/")
        tgt = tgt if tgt.startswith("xl/") else "xl/" + tgt
        cells = []
        for c in ET.fromstring(z.read(tgt)).iter("{%s}c" % NS["m"]):
            col, row = re.match(r"([A-Z]+)(\d+)", c.get("r")).groups()
            ci = 0
            for ch in col:
                ci = ci * 26 + ord(ch) - 64
            v = c.find("m:v", NS)
            val = np.nan
            if v is not None and c.get("t") not in ("s", "str", "inlineStr"):
                try:
                    val = float(v.text)
                except ValueError:
                    pass
            cells.append((int(row) - 1, ci - 1, val))
        nr = max(r for r, _, _ in cells) + 1; nc = max(c for _, c, _ in cells) + 1
        A = np.full((nr, nc), np.nan)
        for r, c, val in cells:
            A[r, c] = val
        out[sh.get("name")] = A
    return out


def convert_zhang(out):
    m3 = read_xlsx(ZHANG / "MOESM3.xlsx"); m4 = read_xlsx(ZHANG / "MOESM4.xlsx")
    # Fig1b: (V_g, V_b, dI/dV) triplets; Fig1e: same dI/dV with n/n0 in column 1
    b1, e1 = m3["Fig1b"], m3["Fig1e"]
    assert np.array_equal(b1[:, 1], e1[:, 1]) and np.array_equal(b1[:, 2], e1[:, 2])
    vg = np.unique(b1[:, 0]); vb = np.unique(b1[:, 1])
    assert b1.shape[0] == vg.size * vb.size
    ig = np.searchsorted(vg, b1[:, 0]); ib = np.searchsorted(vb, b1[:, 1])
    didv = np.full((vb.size, vg.size), np.nan); nu2 = didv.copy()
    didv[ib, ig] = b1[:, 2]; nu2[ib, ig] = e1[:, 0]
    assert not np.isnan(didv).any()
    X = np.c_[np.broadcast_to(vg, nu2.shape).ravel(), np.broadcast_to(vb[:, None], nu2.shape).ravel(),
              np.ones(nu2.size)]
    co = np.linalg.lstsq(X, nu2.ravel(), rcond=None)[0]
    rms = float(np.sqrt(np.mean((X @ co - nu2.ravel()) ** 2)))
    print(f"zhang: n/n0 = {co[0]:.6f} V_g[V] {co[1]:+.6f} V_b[mV] {co[2]:+.6f} (rms {rms:.1e})")
    # Fig2a sheet (= article Fig. 2b): (n/n0, T, dmu/dn) triplets, 79 T rows x 301 n points
    a = m4["Fig2a"]; nn = 301
    n = a[:, 0].reshape(-1, nn); T = a[:, 1].reshape(-1, nn); dm = a[:, 2].reshape(-1, nn)
    assert np.allclose(n, n[:1]) and np.all(T == T[:, :1]) and np.all(np.diff(n[0]) > 0)
    # Fig2b sheet (= article Fig. 2c): n/n0 + 16 mu columns, no header; T from the figure legend
    mb = m4["Fig2b"]
    T_mu = np.array([4.6, 5.76, 7.15, 8.56, 10.16, 11.46, 12.76, 14.26, 15.9, 17.9, 20.19, 24.39, 28.47, 31.96,
                     35.45, 40.8])
    assert mb.shape[1] == 1 + T_mu.size
    panels = {
        "fig1b": dict(bias=vb, gate=vg, didv=didv, nu_2d=nu2),
        "fig2b_dmu_dn": dict(nu=n[0], T_K=T[:, 0], dmu_dn=dm),
        "fig2c_mu": dict(nu=mb[:, 0], T_K=T_mu, mu_meV=mb[:, 1:].T)}
    cal = {"source": "exact linear relation between the V_g of Source Data sheet Fig1b and the n/n0 of sheet Fig1e "
                     f"(fit rms {rms:.0e}): n/n0 = {co[0]:.5f}*V_g[V] {co[1]:+.6f}*V_b[mV] {co[2]:+.5f}; filling "
                     "depends on bias because of the bias-electrode capacitance (C_g/C_b ~ 1/27, ne = C_g V_g - "
                     "C_b V_b); density calibrated by the authors from Landau levels / Chern insulators",
           "V_g_nu_minus4_at_Vb0": round((-4 - co[2]) / co[0], 3), "V_g_nu_plus4_at_Vb0": round((4 - co[2]) / co[0], 3),
           "V_g_cnp_at_Vb0": round(-co[2] / co[0], 3), "V_per_nu": round(1 / co[0], 4),
           "nu_per_mV_bias": round(co[1], 6)}
    common = {"twist_angle_deg": 1.06, "twist_angle_note": "1.06 +- 0.02 deg in the text (from carrier-density "
              "calibration); the Fig. 1b caption says 1.08 deg", "field_T": 0,
              "technique": "planar tunnelling, graphite probe through 2-6 layer hBN"}
    pm = {
        "fig1b": {
            "description": "Fig. 1b / 1e: planar-tunnelling dI/dV_b as a function of V_b and V_g (whole sample, no "
                           "site resolution). Fig. 1e of the paper is the same data plotted against n/n0, given here "
                           "as nu_2d (per pixel, because filling depends on V_b).",
            "source_files": ["MOESM3.xlsx sheets Fig1b, Fig1e"],
            "temperature_K": 0.3, "setpoint": "not applicable (fixed tunnel barrier)",
            "lockin": "V_ac = 0.8 mV, 11.07 Hz (on the bias)",
            "units": {"bias": "mV", "gate": "V", "didv": "arbitrary units (as stored)", "nu_2d": "n/n0"},
            "layout": "didv and nu_2d are (n_bias, n_gate)",
            "note": "The phonon-assisted tunnelling gap near V_b = 0 (+-22 mV onsets) dominates the raw map. The "
                    "paper says Fig. 1e is also normalised by a transmission coefficient T(n) ~ exp(0.258 n/n0); "
                    "the Source Data dI/dV values of sheets Fig1b and Fig1e are identical, so either both or neither "
                    "include it. No normalisation was applied here.",
            "gate_to_filling": cal, **common},
        "fig2b_dmu_dn": {
            "description": "Fig. 2b: inverse compressibility dmu/dn vs filling n/n0 (electron side) and temperature "
                           "4.5-87 K (Source Data sheet named 'Fig2a')",
            "source_files": ["MOESM4.xlsx sheet Fig2a"],
            "temperature_K": "4.5-87 (T_K per row)",
            "units": {"nu": "n/n0", "T_K": "K", "dmu_dn": "1e-12 meV cm^2 (colour bar of Fig. 2b)"},
            "layout": "dmu_dn is (n_T, n_nu); T_K is non-decreasing and the first 14 rows share T = 4.477 K "
                      "(repeated sweeps, kept as stored); the nu grid is non-uniform",
            "note": "dmu/dn is derived by the authors from dI_n/dV_b and dI_n/dV_g (Eq. 4 of the paper); values "
                    "diverge where the denominator crosses zero (range about -2e4..2e4).",
            **common},
        "fig2c_mu": {
            "description": "Fig. 2c: chemical potential mu(n/n0) at 16 temperatures, from the authors' integration "
                           "of dmu/dn (Source Data sheet named 'Fig2b')",
            "source_files": ["MOESM4.xlsx sheet Fig2b"],
            "units": {"nu": "n/n0", "T_K": "K", "mu_meV": "meV"},
            "layout": "mu_meV is (n_T, n_nu)",
            "T_assignment": "The sheet has no header. The 16 temperatures are the Fig. 2c legend, assigned to the "
                            "columns in increasing order (mu at n/n0 ~ 3.4 rises with column index, as in the "
                            "figure). Cross-check: integrating fig2b_dmu_dn at the legend temperatures and matching "
                            "the curves gives a best-match temperature that increases with column index; 10 of 16 "
                            "columns match exactly, the others within one or two legend steps. Treat the T labels "
                            "as inferred.",
            **common}}
    meta = {
        "id": "zhang2026",
        "paper": "Z. Zhang, S. Wu, D. Calugaru, H. Hu, T. Taniguchi, K. Watanabe, B. A. Bernevig and E. Y. Andrei, "
                 "Entropy plateaus, combinatorial degeneracy, local moments, and heavy-fermion mass renormalization "
                 "in magic-angle graphene, Nat. Commun. 17, 9785 (2026)",
        "doi": "10.1038/s41467-026-76179-y",
        "data_doi": None,
        "data_url": "https://doi.org/10.1038/s41467-026-76179-y (Source Data files MOESM3.xlsx, MOESM4.xlsx)",
        "licence": LICENCE, "licence_url": LICENCE_URL,
        "licence_note": "the article is Open Access under CC BY 4.0; the Source Data are part of its supplementary "
                        "material and carry no separate licence line",
        "changes": "Source Data xlsx sheets converted to npz; Fig1b triplets rearranged onto their complete "
                   "(V_b, V_g) grid with n/n0 from sheet Fig1e attached per pixel; dmu/dn triplets reshaped to "
                   "(T, n/n0); mu columns transposed and labelled with the Fig. 2c legend temperatures; axes sorted "
                   "increasing; no other processing.",
        "nominal_grid_point_hypothesis": grid_hypothesis(1.06),
        "panels": pm}
    readme = readme_text(
        "Zhang et al. 2026: planar tunnelling dI/dV(V_b, V_g) and inverse compressibility dmu/dn(n, T)",
        meta["paper"], meta["doi"], "Source Data of the article (MOESM3.xlsx, MOESM4.xlsx)",
        "Panels: `fig1b.npz` (bias mV, gate V, didv arb. units, nu_2d = n/n0 per pixel; 0.3 K), `fig2b_dmu_dn.npz` "
        "(nu, T_K, dmu_dn in 1e-12 meV cm^2) and `fig2c_mu.npz` (nu, T_K, mu_meV). Planar tunnelling through hBN "
        "with a graphite probe, not STM; whole-sample average.",
        meta["changes"])
    write_dataset(out, "zhang2026", meta, panels, readme)


# ---------------------------------------------------------------- check plots
def check_plots(out, png_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("grey_black", ["#e6e6e6", "#000000"])
    png_dir = Path(png_dir); png_dir.mkdir(parents=True, exist_ok=True)

    def lim(M):
        return np.nanpercentile(M, 2), np.nanpercentile(M, 98)

    def nu_axis(ax, cal):
        if not cal or "V_per_nu" not in cal:
            return
        c = cal.get("V_g_cnp", cal.get("V_g_cnp_at_Vb0")); s = cal["V_per_nu"]
        sec = ax.secondary_yaxis("right", functions=(lambda v: (v - c) / s, lambda n: c + n * s))
        sec.set_ylabel("ν (calibration in meta)")
        sec.set_yticks(range(-4, 5))

    paths = []
    for ds in ("wong2020", "oh2021", "choi2021natphys"):
        meta = json.loads((out / ds / "meta.json").read_text())
        for name, pmeta in meta["panels"].items():
            d = np.load(out / ds / pmeta["file"])
            fig, ax = plt.subplots(figsize=(5.5, 6.5))
            vmin, vmax = lim(d["didv"])
            ax.pcolormesh(d["bias"], d["gate"], d["didv"].T, cmap=cmap, vmin=vmin, vmax=vmax, shading="nearest")
            ax.set_xlabel("bias (mV)"); ax.set_ylabel("gate (V)")
            ax.set_title(f"{ds} {name}\ndidv {d['didv'].shape} [{pmeta['units']['didv'][:20]}]", fontsize=9)
            nu_axis(ax, pmeta.get("gate_to_filling"))
            fig.tight_layout(); p = png_dir / f"{ds}_{name}.png"; fig.savefig(p, dpi=110); plt.close(fig)
            paths.append(p)
    # Hu
    d = np.load(out / "hu2025/fig1c.npz")
    fig, axs = plt.subplots(1, 2, figsize=(11, 6.5))
    for ax, (e0, e1) in zip(axs, ((d["photon_energy_eV"].min(), d["photon_energy_eV"].max()), (1.745, 1.795))):
        sel = (d["photon_energy_eV"] >= e0) & (d["photon_energy_eV"] <= e1)
        M = d["dR_over_R0"][sel]
        vmin, vmax = lim(M)
        ax.pcolormesh(d["photon_energy_eV"][sel], d["nu"], M.T, cmap=cmap, vmin=vmin, vmax=vmax, shading="nearest")
        ax.set_xlabel("photon energy (eV)"); ax.set_ylabel("ν"); ax.set_title(f"hu2025 fig1c ΔR/R0 {e0:.3f}-{e1:.3f} eV")
    fig.tight_layout(); p = png_dir / "hu2025_fig1c.png"; fig.savefig(p, dpi=110); plt.close(fig); paths.append(p)
    # Zhang
    d = np.load(out / "zhang2026/fig1b.npz")
    fig, axs = plt.subplots(1, 2, figsize=(11, 6.5))
    vmin, vmax = lim(d["didv"])
    axs[0].pcolormesh(d["bias"], d["gate"], d["didv"].T, cmap=cmap, vmin=vmin, vmax=vmax, shading="nearest")
    axs[0].set_xlabel("bias (mV)"); axs[0].set_ylabel("gate (V)"); axs[0].set_title("zhang2026 fig1b vs V_g")
    B = np.broadcast_to(d["bias"][:, None], d["didv"].shape)
    axs[1].pcolormesh(B.T, d["nu_2d"].T, d["didv"].T, cmap=cmap, vmin=vmin, vmax=vmax, shading="gouraud")
    axs[1].set_xlabel("bias (mV)"); axs[1].set_ylabel("n/n0"); axs[1].set_title("same vs nu_2d (= paper Fig. 1e)")
    axs[1].set_ylim(-4.6, 4.6)
    fig.tight_layout(); p = png_dir / "zhang2026_fig1b.png"; fig.savefig(p, dpi=110); plt.close(fig); paths.append(p)
    d = np.load(out / "zhang2026/fig2b_dmu_dn.npz"); m = np.load(out / "zhang2026/fig2c_mu.npz")
    fig, axs = plt.subplots(1, 2, figsize=(11, 5))
    axs[0].pcolormesh(d["nu"], np.arange(d["T_K"].size), d["dmu_dn"], cmap="jet", vmin=-15, vmax=85, shading="nearest")
    ticks = np.arange(0, d["T_K"].size, 8)
    axs[0].set_yticks(ticks, [f"{t:.1f}" for t in d["T_K"][ticks]])
    axs[0].set_xlabel("n/n0"); axs[0].set_ylabel("T (K), row index axis"); axs[0].set_title("fig2b dμ/dn (1e-12 meV cm²)")
    for k, t in enumerate(m["T_K"]):
        axs[1].plot(m["nu"], m["mu_meV"][k], color=plt.cm.plasma(k / 16), lw=1, label=f"{t:g}")
    axs[1].legend(fontsize=6, ncol=2); axs[1].set_xlabel("n/n0"); axs[1].set_ylabel("μ (meV)"); axs[1].set_title("fig2c μ")
    fig.tight_layout(); p = png_dir / "zhang2026_fig2.png"; fig.savefig(p, dpi=110); plt.close(fig); paths.append(p)
    print("PNGs:"); [print("  ", p) for p in paths]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HOME / "git/cascade-hunters-data/experiment"))
    ap.add_argument("--choi-dir", required=True, help="new empty directory for (or with) the unpacked Choi Fig4a zip")
    ap.add_argument("--png-dir", default=None, help="write check plots here (not into --out)")
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    convert_wong(out); convert_oh(out); convert_choi(out, a.choi_dir); convert_hu(out); convert_zhang(out)
    if a.png_dir:
        check_plots(out, a.png_dir)


if __name__ == "__main__":
    main()
