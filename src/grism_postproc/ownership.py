"""Line ownership: lines of several objects that are the same photons form one physical line; a physical line that
several objects' 2D spectra hold is ambiguous, with a primary owner.

1. Physical lines: two lines are one physical line when they form a same-line pair (identity.py: identical
   throughput-corrected own-trace flux at the copy column, and the other 2D detects the line there); pairs join lines
   transitively. The claimants of a physical line: the objects of its lines and every object of a same-line pair, each
   with the line's column in its own 2D.
2. Fits, for physical lines with two or more claimants. In the 2D of each claimant (a frame), fit pixels: valid pixels
   within HALF_FIT columns of the line's column there, on the rows where some claimant's line image reaches ROW_LIGHT
   of its peak (+-1 row); per-row background: the median of the valid pixels BG columns away; pixel weights as the
   cleaning. Each claimant's line image (clean.py: its own detection-band light at its row; the frame's own object as
   its module copies at one column, another claimant as its module-A copy unmirrored or module-B copy mirrored,
   whichever fits better, when its spectrum covers the line) is fitted alone over the cleaning's widths, shears and row
   and column shifts: chi2 per frame and claimant. With a trace model (traces.py), each copy's row and its column in the
   claimant's own 2D come from the curved traces at the line's column instead of the constant offsets.
3. Primary owner: for each pair of claimants (a, b), the mean of chi2(b) - chi2(a) over the frames that fitted both
   (each claimant's advantage in its own 2D cancels). The primary owner is the claimant whose smallest mean advantage
   over the others is largest; margin: that smallest advantage, rounded to 0.1. Module evidence first: in a 2D
   combining both modules a copy holds one module's share of the exposures, so a same-line pair whose fluxes are
   identical under one hypothesis only names the original (identity.py hint); when the hints of a physical line's
   pairs all name the same claimant, it is the primary owner (basis module, else shape).
4. Status: neighbour when the cleaning gave the line to a neighbour (line list ownership neighbour; primary owner: the
   main neighbour of the cleaning's on-trace feature covering the line, -1 without one); ambiguous when two or more
   claimants were fitted (blind visual checks showed that most shared lines cannot be assigned from the images); else
   own (primary owner: the object itself).
5. Systems: an O3+Hb or HeI+Pag line (line list class) and the object's other lines (not a neighbour's) within TOL
   columns of the other lines of its set at its redshift form one system, which takes the status, primary owner and
   margin of its brightest line (calibrated S/N).
Ported from explore/line_scenarios/ownership_refit.py (with same-line pairs, as ownership_refit_v2) and
step1_catalogue.py with the same arithmetic. Inputs: the line list (lines.py), identity.py pairs and the cleaning's
features (clean.py). Writes lines.parquet (the line list plus pline, system, status, primary, margin, n_claimants,
claimants), fits.parquet (one fit per physical line, frame and claimant; claimant -1 with an error when a frame could
not be loaded) and owners.parquet (per physical line: claimants, primary, rival, margin, basis, mean advantages S)
into a new --output-dir. Run as python -m grism_postproc.ownership.
"""
from __future__ import annotations

import argparse
import re
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import clean, config, memory, traces
from .instrument import DWAVE_A, NCOL, NROW, TRACE_ROW, WAVE0_A

HALF_FIT = 8              # columns on each side of the line that are fitted
BG = (10, 30)             # columns: inner and outer distance of the per-row background
ROW_LIGHT = 0.02          # fit rows: where some claimant's line image reaches this share of its peak (+-1 row)
TOL = 3.0                 # columns: a line of the other object this close to the copy column is the same line
EDGE = 2                  # columns: a cleaning feature covers a line within its column range +- EDGE
SYSTEM = {"O3+Hb": (4960.295, 4862.683), "HeI+Pag": (10941.09,)}   # A: the other lines of a set (lines.py SETS)
FIT_COLUMNS = ["pline", "frame", "claimant", "column", "pixels", "chi2_bg", "chi2", "amount", "shape", "error"]


def physical_lines(lines, links):
    """(physical line of each line_id, claimants {object: column in its 2D} of each physical line) from the same-line
    pairs links."""
    cat = {t: g for t, g in lines.groupby("id")}
    parent = {i: i for i in lines.line_id}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    claims = {i: {t: float(x)} for i, t, x in zip(lines.line_id, lines.id, lines.column)}
    for q in links.itertuples():
        claims[q.line_id].setdefault(q.u, float(q.x_u))
        if q.u in cat:
            dl = np.abs(cat[q.u].column.to_numpy() - q.x_u)
            if dl.min() <= TOL:
                parent[root(int(cat[q.u].line_id.iloc[int(np.argmin(dl))]))] = root(q.line_id)
    pline = {i: root(i) for i in lines.line_id}
    merged = {}
    for i, p in pline.items():
        for u, x in claims[i].items():
            merged.setdefault(p, {}).setdefault(u, x)
    return pline, merged


def fit_frame(job):
    """Fits of every claimant alone at each physical line of one frame f (step 2): [fit record]."""
    f, jobs = job
    need = {c for _, _, cl in jobs for c in cl if c != f}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)              # all-NaN medians of empty rows
        try:
            inp = clean.load(f, keep=lambda i: i in need)
        except (OSError, ValueError, KeyError, IndexError) as exc:   # recorded, the run goes on
            return [dict(pline=p, frame=f, claimant=-1, error=f"{type(exc).__name__}: {exc}"[:120]) for p, _, _ in jobs]
        T, ST, wA = inp["T"], inp["ST"], inp["wA_col"]
        mirror = T["module"] == "B"
        T_SPEC = ((mirror, None),) if wA is None else ((False, wA), (True, 1.0 - wA))
        valid, w_all = T["valid"], clean.weights(T)
        L = np.where(valid, T["L"], 0.0)
        src = {s.id: s for s in inp["sources"]}
        out = []
        for p, xf, cl in jobs:
            x0 = int(round(xf))
            cols = np.arange(max(x0 - HALF_FIT - 4, 0), min(x0 + HALF_FIT + 4, NCOL - 1) + 1)
            side = np.r_[np.arange(x0 - BG[1], x0 - BG[0] + 1), np.arange(x0 + BG[0], x0 + BG[1] + 1)]
            side = side[(side >= 0) & (side < NCOL)]
            bg = np.array([np.median(L[r, side][valid[r, side]]) if valid[r, side].sum() >= 5 else 0.0
                           for r in range(NROW)])
            opts = {}                                 # claimant -> [(stamp, row, spec)]: its copies covering the line
            for c in cl:
                if c == f:
                    opts[c] = [(ST, float(TRACE_ROW), T_SPEC)]
                elif c in src and traces.enabled():
                    s = src[c]
                    opts[c] = [(s.stamp, float(TRACE_ROW + dr[0]), ((m == "B", None),))
                               for m, cn, dr in traces.copies(f, c, [xf]) if s.cov[0] - 3 <= cn[0] <= s.cov[1] + 3]
                elif c in src:
                    s = src[c]
                    opts[c] = [(s.stamp, float(TRACE_ROW + s.dy), spec)
                               for spec, e, _ in clean.neighbour_copies(s, xf, mirror, wA)
                               if s.cov[0] - 3 <= xf - e <= s.cov[1] + 3]
            rows = np.zeros(NROW, bool)
            for ops in opts.values():
                for stamp, row0, spec in ops:
                    im = clean.draw(stamp, ST.CD, cols, row0, xf, spec, 1.2, 0.0).sum(1)
                    if im.max() > 0:
                        rows |= im >= ROW_LIGHT * im.max()
            rows = np.convolve(rows, np.ones(3), "same") > 0
            use = valid[:, cols] & rows[:, None] & (np.abs(cols - xf) <= HALF_FIT)[None, :]
            R, w = (L[:, cols] - bg[:, None]) * use, w_all[:, cols] * use
            for c in cl:
                best = None
                for stamp, row0, spec in opts.get(c, []):
                    bs = clean.bases(stamp, ST.CD, cols, row0, xf, spec)
                    b = clean.fit_shape(bs, R, w, use) if bs else None
                    if b is not None and (best is None or b[0] < best[0]):
                        best = b
                out.append(dict(pline=p, frame=f, claimant=c, column=round(xf, 1), pixels=int(use.sum()),
                                chi2_bg=float(np.sum(w * R * R)), chi2=best[0] if best else np.nan,
                                amount=best[1] if best else np.nan, shape=str(best[3]) if best else "", error=""))
    return out


def decide(fits_, merged):
    """Per physical line: fitted claimants, primary owner, closest rival, margin and mean advantages (step 3)."""
    out = []
    for p, g in fits_[fits_.claimant >= 0].groupby("pline"):
        tab = g.pivot_table(index="frame", columns="claimant", values="chi2", aggfunc="first")   # all-NaN dropped
        cl = list(tab.columns)
        if not cl:
            continue
        M = pd.DataFrame(np.nan, index=cl, columns=cl)          # M[a, b]: mean chi2(b) - chi2(a) where both fitted
        n = pd.DataFrame(0, index=cl, columns=cl)
        for x in cl:
            for y in cl:
                both = tab[[x, y]].dropna() if x != y else tab.iloc[:0]
                if len(both):
                    M.loc[x, y], n.loc[x, y] = float((both[y] - both[x]).mean()), len(both)
        worst = M.min(axis=1)
        best = worst.idxmax() if worst.notna().any() else cl[0]
        rival = M.loc[best].drop(best).idxmin() if len(cl) > 1 and M.loc[best].drop(best).notna().any() else -1
        out.append(dict(pline=p, claimants=len(merged[p]), fitted=len(cl), primary=int(best), rival=int(rival),
                        margin=round(float(M.loc[best, rival]), 1) if rival >= 0 else np.nan,
                        frames=int(n.loc[best, rival]) if rival >= 0 else 0,
                        S=";".join(f"{c}:{M.loc[best, c]:.1f}" for c in sorted(cl, key=lambda c: (
                            c != best, M.loc[best, c] if np.isfinite(M.loc[best, c]) else np.inf)))))
    return pd.DataFrame(out, columns=["pline", "claimants", "fitted", "primary", "rival", "margin", "frames", "S"])


def module_owners(hints, pline):
    """Physical lines whose linking pairs' module hints all name one original: {physical line: object}."""
    q = hints.assign(pline=hints.line_id.map(pline), orig=np.where(hints.hint == "t", hints.t, hints.u))
    q = q.dropna(subset=["pline"])
    return {int(p): int(g.orig.iloc[0]) for p, g in q.groupby("pline") if g.orig.nunique() == 1}


def main_neighbours(lines, features):
    """The cleaning's main neighbour of each line: the neighbour id that starts best_N of the brightest on-trace
    feature of its object covering its column (+- EDGE); -1 without one."""
    fb = {t: g for t, g in features[features.on_trace].groupby("id")}
    out = []
    for t, x in zip(lines.id, lines.column):
        k = fb[t][(fb[t].col_lo - EDGE <= x) & (x <= fb[t].col_hi + EDGE)] if t in fb else []
        m = re.match(r"(\d+)", str(k.loc[k.peak_snr.idxmax()].best_N)) if len(k) else None
        out.append(int(m.group(1)) if m else -1)
    return out


def systems(lines):
    """System of every line (step 5): the line_id of the brightest O3+Hb or HeI+Pag line of its object whose set
    places one of its other lines within TOL columns of it, else the line's own line_id."""
    unit = dict(zip(lines.line_id, lines.line_id))
    for _, g in lines[lines.ownership != "neighbour"].groupby("id"):
        for a in g[g.line_class.isin(list(SYSTEM))].sort_values("cal_snr", ascending=False).itertuples():
            if unit[a.line_id] != a.line_id:
                continue
            x = np.array([(w * (1 + a.z) - WAVE0_A) / DWAVE_A for w in SYSTEM[a.line_class]])
            for m in g.itertuples():
                if m.line_id != a.line_id and unit[m.line_id] == m.line_id and np.abs(m.column - x).min() <= TOL:
                    unit[m.line_id] = a.line_id
    return lines.line_id.map(unit)


def ownership(cfg_path, lines, pairs, features, workers=1):
    """(lines with physical line, system, status, primary owner, margin and claimants; fits; owners)."""
    links = pairs[pairs.same_line]
    pline, merged = physical_lines(lines, links)
    by_frame = {}
    for p, cl in merged.items():
        if len(cl) > 1:
            for f, x in cl.items():
                by_frame.setdefault(f, []).append((p, x, list(cl)))
    jobs = [(f, by_frame[f]) for f in sorted(by_frame)]
    print(f"{len(merged)} physical lines, {sum(len(c) > 1 for c in merged.values())} with several claimants, "
          f"{len(jobs)} frames to fit", flush=True)
    with Pool(workers, initializer=config.setup, initargs=(cfg_path,)) as pool:
        fits_ = pd.DataFrame([r for out in pool.map(fit_frame, jobs, chunksize=4) for r in out], columns=FIT_COLUMNS)
    owners = decide(fits_, merged)
    mod = module_owners(links[links.hint != ""], pline)
    hit = owners.pline.isin(list(mod)) & np.array([mod.get(p, -1) in merged[p] for p in owners.pline], bool)
    owners.loc[hit, "primary"] = owners.loc[hit, "pline"].map(mod)
    owners["basis"] = np.where(hit, "module", "shape")
    d = lines.copy()
    d["pline"] = d.line_id.map(pline)
    d["system"] = systems(d)
    fitted = fits_[(fits_.claimant >= 0) & fits_.chi2.notna()].groupby("pline").claimant.unique()
    claimants = [sorted(int(c) for c in fitted.get(p, [])) or [t] for p, t in zip(d.pline, d.id)]
    shared = np.array([len(c) > 1 for c in claimants], bool)
    o = owners.set_index("pline")
    d["status"] = np.where(d.ownership == "neighbour", "neighbour", np.where(shared, "ambiguous", "own"))
    d["primary"] = np.where(d.status == "neighbour", main_neighbours(d, features), np.where(
        shared, o.primary.reindex(d.pline).fillna(-1).astype(int).to_numpy(), d.id))
    d["margin"] = np.where(d.status == "ambiguous", o.margin.reindex(d.pline).to_numpy(), np.nan)
    d["n_claimants"] = [len(c) for c in claimants]
    d["claimants"] = [";".join(str(c) for c in cs) for cs in claimants]
    lead = d.sort_values("cal_snr", ascending=False).drop_duplicates("system").set_index("system")
    for c in ("status", "primary", "margin"):
        d[c] = lead[c].reindex(d.system).to_numpy()
    return d, fits_, owners


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--lines", type=Path, required=True, help="line list (lines.py lines.parquet)")
    ap.add_argument("--pairs", type=Path, required=True, help="identity.py pairs.parquet")
    ap.add_argument("--clean", type=Path, required=True, help="clean.py output folder (features.parquet)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.output_dir.exists():
        print(f"refusing to overwrite {a.output_dir}", file=sys.stderr)
        return 1
    memory.guard(config.load(a.config)["run"]["max_memory_gb"])
    cfg, _ = config.setup(a.config)
    feats = pd.read_parquet(a.clean / "features.parquet", columns=["id", "col_lo", "col_hi", "peak_snr", "on_trace",
                                                                     "best_N"])
    d, fits_, owners = ownership(cfg["path"], pd.read_parquet(a.lines), pd.read_parquet(a.pairs), feats, a.workers)
    a.output_dir.mkdir(parents=True)
    for name, t in (("lines", d), ("fits", fits_), ("owners", owners)):
        t.to_parquet(a.output_dir / f"{name}.parquet", index=False)
    print("lines:", d.status.value_counts().to_dict(), " frame errors:", int((fits_.claimant < 0).sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
