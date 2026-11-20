"""Line identity: which lines of two objects' 2D spectra are the same photons, judged by identical fluxes.

A neighbour u's line appears in object t's 2D shifted along the dispersion by their offset dx and across it by dy
(catalogue positions and t's cutout WCS; scene.neighbours); module-A exposures place it at +dx, module-B exposures
(mirrored) at -dx. The same photons from the same exposures give identical count rates in both 2D spectra. Each 2D is
flux calibrated per exposure with the grism response at the wavelength its own trace assigns to each column
(data/grismr_response.csv, the relresponse of the F356W GRISMR photom reference files), so a count rate is flux /
response. In a 2D combining both modules the original line has all exposures at one column, while a copy is made by
one module's exposures only, diluted by their share.
1. Pairs: each line of t (column x) and each other object u of the field within scene.NEIGHBOUR_BOX with a 2D and
   |dy| <= DY_MAX: the copy column in u's 2D is x - dx (module A, when t has module-A exposures) or x + dx (module B),
   inside the 2D. With a trace model (traces.py), u's column and row offset come from both objects' curved traces in
   their shared exposures, at the line's column (one copy per shared module), for the objects within SEARCH_DY rows
   by catalogue offset.
2. Flux of each object's line in its own 2D: the LINE2D sum over its own trace (rows TRACE_ROW +- HR) and columns +-
   HC around the line, minus each row's median SIDE columns away; every pixel must be valid; error from WHT2D. The
   same physical aperture holds the same photons whatever their owner; identical own-trace fluxes mean the photons
   lie fully on both objects' traces: one line counted twice.
3. Count rates under two hypotheses: t's line is the original (all of t's exposures at x) and u's 2D shows the copy of
   that module (that module's share of u's exposures at the copy column), or the reverse. resid_t, resid_u: ln of the
   ratio of the two count rates under each hypothesis.
4. identical: |resid| <= ID_TOL under either hypothesis (about twice the 4-6% agreement of the same sky aperture in two
   2D spectra); identical5 records the 0.05 level. hint: the hypothesis that fits when only one does (t or u).
5. same_line: identical, and u's 2D has a finder candidate with calibrated S/N > CAL_MIN within TOL columns of the
   copy column (sighted). Unrelated lines often have similar fluxes, so identity alone links lines by chance.
Ported from explore/line_scenarios/line_identity.py (v3) with the same arithmetic. Inputs: the line list (id, line_id,
column) and the finder's candidates (id, column, cal). Writes pairs.parquet (line_id, t, u, columns, module, fluxes and
errors, module shares, residuals, identical, sighted, same_line, hint) into a new --output-dir. Run as
python -m grism_postproc.identity.
"""
from __future__ import annotations

import argparse
import sys
from importlib.resources import files
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

from . import config, memory, scene, traces
from . import instrument as inst

DY_MAX = 8.0              # rows: largest row offset of a neighbour whose line can reach the target's trace
HC, HR = 5, 3             # aperture half widths: columns around the line, rows around the object's own trace
SIDE = (8, 30)            # columns: inner and outer distance of the per-row background
ID_TOL = 0.10             # |ln count-rate ratio| of identical lines (about twice the measurement floor)
TOL = 3.0                 # columns: a finder candidate this close to the copy column sights the line
CAL_MIN = 5.0             # calibrated S/N of a sighting candidate (the finder's accepted-line threshold)
SEARCH_DY = 20.0          # rows: catalogue offset within which neighbours are placed with their traces
PAIR_COLUMNS = ["line_id", "t", "u", "x_t", "x_u", "dy", "module", "f_t", "e_t", "f_u", "e_u", "share_a_t",
                "share_a_u", "resid_t", "resid_u"]


def response():
    """{module: (wavelength um, relresponse)} of the instrument's response file (instrument.RESPONSE: relative to the
    package or absolute; NIRCam: F356W GRISMR order 1, data/grismr_response.csv); a module without its own curve
    uses module A's."""
    if not inst.RESPONSE:
        raise ValueError(f"instrument {inst.NAME} has no response file: set [instrument] response")
    path = Path(inst.RESPONSE)
    r = pd.read_csv(path if path.is_absolute() else files("grism_postproc") / path, comment="#",
                    float_precision="round_trip")
    out = {m: (g.wavelength_um.to_numpy(), g.relresponse.to_numpy()) for m, g in r.groupby("module")}
    return out | {m: out["A"] for m in "AB" if m not in out}


_RESP = {}


def resp():
    """response(), read once per process and instrument."""
    if inst.NAME not in _RESP:
        _RESP[inst.NAME] = response()
    return _RESP[inst.NAME]


def frame(t):
    """LINE2D, WHT2D and per-column module-A share of object t's 2D."""
    path = config.OBJ.at[t, "spectrum_2d"]
    with fits.open(path, memmap=False) as h:
        L, w = (np.asarray(h[inst.EXT[e]].data, float) for e in ("line", "weight"))
    return L, w, scene.module_a_share(path)


def aperture(L, w, rows, x):
    """Background-subtracted flux and error of rows x columns round(x) +- HC; NaN unless every pixel is valid."""
    x0 = int(round(x))
    cols = np.arange(x0 - HC, x0 + HC + 1)
    if cols.min() < 0 or cols.max() >= L.shape[1] or rows.min() < 0 or rows.max() >= L.shape[0]:
        return np.nan, np.nan
    side = np.r_[np.arange(x0 - SIDE[1], x0 - SIDE[0] + 1), np.arange(x0 + SIDE[0], x0 + SIDE[1] + 1)]
    side = side[(side >= 0) & (side < L.shape[1])]
    ok = np.isfinite(L) & np.isfinite(w) & (w > 0)
    if not ok[np.ix_(rows, cols)].all():
        return np.nan, np.nan
    bg = np.array([np.median(L[r, side][ok[r, side]]) if ok[r, side].sum() >= 5 else np.nan for r in rows])
    if not np.isfinite(bg).all():
        return np.nan, np.nan
    return float((L[np.ix_(rows, cols)] - bg[:, None]).sum()), float(np.sqrt((1 / w[np.ix_(rows, cols)]).sum()))


def conv(share_a, x, copy=None):
    """Flux per unit count rate at column x of a 2D with module-A share share_a: all exposures (original) or only those
    of module copy (its share times its response)."""
    lam = inst.WAVE0 + inst.DWAVE * x
    rA, rB = (float(np.interp(lam, *resp()[m])) for m in "AB")
    if copy is None:
        return share_a * rA + (1 - share_a) * rB
    return share_a * rA if copy == "A" else (1 - share_a) * rB


def job(args):
    """Pairs of object t's lines (line_id, column) with its neighbours: ([pair record], [unreadable neighbour])."""
    t, lines = args
    CD, has_a, has_b = scene.geometry(t)
    has_2d = config.OBJ.spectrum_2d != ""
    if traces.enabled():
        xs = np.array([x for _, x in lines])
        cp = {int(u): traces.copies(t, int(u), xs) for u, _, _ in scene.neighbours(t, CD, SEARCH_DY) if has_2d[u]}
        tests = [(i, x, u, float(cu[k]), float(dr[k]), m) for k, (i, x) in enumerate(lines) for u, c in cp.items()
                 for m, cu, dr in c if abs(dr[k]) <= DY_MAX]
    else:
        tests = [(i, x, int(u), x + s * dx, dy, m) for i, x in lines for u, dx, dy in scene.neighbours(t, CD, DY_MAX)
                 if has_2d[u] for m, s, ok in (("A", -1, has_a), ("B", 1, has_b)) if ok]
    Lt, wt, at = frame(t)
    rows = np.arange(inst.TRACE_ROW - HR, inst.TRACE_ROW + HR + 1)
    out, cache, bad = [], {}, []
    for line_id, x_t, u, x_u, dy, mod in tests:
        if not 0 <= x_u < inst.NCOL:
            continue
        if u not in cache:
            try:
                cache[u] = frame(u)
            except OSError:                                              # recorded, the pair is left out
                cache[u] = None
                bad.append(u)
        if cache[u] is None:
            continue
        Lu, wu, au = cache[u]
        f_t, e_t = aperture(Lt, wt, rows, x_t)
        f_u, e_u = aperture(Lu, wu, rows, x_u)
        k_t, k_u = int(np.clip(round(x_t), 0, len(at) - 1)), int(np.clip(round(x_u), 0, len(au) - 1))
        c_t_orig, c_u_copy = conv(at[k_t], x_t), conv(au[k_u], x_u, mod)
        c_u_orig, c_t_copy = conv(au[k_u], x_u), conv(at[k_t], x_t, mod)
        ok = f_t > 0 and f_u > 0 and min(c_t_orig, c_u_copy, c_u_orig, c_t_copy) > 0
        r_t = np.log((f_u / c_u_copy) / (f_t / c_t_orig)) if ok else np.nan     # t's line is the original
        r_u = np.log((f_t / c_t_copy) / (f_u / c_u_orig)) if ok else np.nan     # u's line is the original
        out.append(dict(line_id=line_id, t=t, u=u, x_t=x_t, x_u=round(x_u, 2), dy=round(dy, 2), module=mod,
                        f_t=f_t, e_t=e_t, f_u=f_u, e_u=e_u, share_a_t=round(float(at[k_t]), 3),
                        share_a_u=round(float(au[k_u]), 3), resid_t=r_t, resid_u=r_u))
    return out, bad


def pairs(cfg_path, lines, candidates, workers=1):
    """Pairs table of the lines (id, line_id, column) given the finder's candidates (id, column, cal)."""
    jobs = [(int(t), list(zip(g.line_id.tolist(), g.column.astype(float).tolist()))) for t, g in lines.groupby("id")]
    with Pool(workers, initializer=config.setup, initargs=(cfg_path,)) as pool:
        res = pool.map(job, jobs, chunksize=4)
    bad = sorted({u for _, b in res for u in b})
    if bad:
        print(f"unreadable 2D spectra left out of the pairs: {bad[:20]}{' ...' if len(bad) > 20 else ''}")
    d = pd.DataFrame([r for o, _ in res for r in o], columns=PAIR_COLUMNS)
    cb = {t: g.column.to_numpy() for t, g in candidates[candidates.cal > CAL_MIN].groupby("id")}
    d["sighted"] = [u in cb and np.abs(cb[u] - x).min() <= TOL for u, x in zip(d.u, d.x_u)]
    best = np.fmin(d.resid_t.abs(), d.resid_u.abs())
    d["identical"], d["identical5"] = best <= ID_TOL, best <= ID_TOL / 2
    d["same_line"] = d.identical & d.sighted
    d["hint"] = np.where((d.resid_t.abs() <= ID_TOL) & ~(d.resid_u.abs() <= ID_TOL), "t",
                         np.where((d.resid_u.abs() <= ID_TOL) & ~(d.resid_t.abs() <= ID_TOL), "u", ""))
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--lines", type=Path, required=True, help="line list (lines.py lines.parquet)")
    ap.add_argument("--candidates", type=Path, required=True, help="finder candidates (finder.py candidates.parquet)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.output_dir.exists():
        print(f"refusing to overwrite {a.output_dir}", file=sys.stderr)
        return 1
    memory.guard(config.load(a.config)["run"]["max_memory_gb"])
    cfg, _ = config.setup(a.config)
    lines = pd.read_parquet(a.lines, columns=["id", "line_id", "column"])
    d = pairs(cfg["path"], lines, pd.read_parquet(a.candidates, columns=["id", "column", "cal"]), a.workers)
    a.output_dir.mkdir(parents=True)
    d.to_parquet(a.output_dir / "pairs.parquet", index=False)
    print(f"{len(d)} pairs; identical {int(d.identical.sum())}; same line {int(d.same_line.sum())}; lines with a "
          f"same-line partner {d[d.same_line].line_id.nunique()} of {len(lines)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
