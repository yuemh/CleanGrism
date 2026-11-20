"""Artifact vetoes on the owned lines: unresolved hot pixels and lines where a bright continuum starts or ends.

Measured in each line's own 2D, on the trace rows TRACE_ROWS unless stated. Edge, streak and flux loss are flags only:
blind visual checks found real lines among them (compact lines near the data end; strong extended lines of rotating
galaxies; lines blended with a neighbour's).
1. Edge (flag_edge): the line lies within EDGE columns of the first or last column with valid trace data.
2. Streak (flag_streak): in columns x +- 1, at least STREAK of the positive LINE2D flux of all rows lies outside the
   object's light rows (its line image's row profile, images.line_image, reaches LIGHT of its peak, widened by one
   row); NaN without a line image.
3. Continuum boundary (veto boundary): the continuum S/N per column (SPEC2D - LINE2D over the trace rows) changes
   across the line (median of x-15..x-5 vs x+5..x+15) by at least JUMP of the larger side, which reaches CONT_MIN per
   column; not when the line is one of two or more lines that one redshift explains (redshift.py on the same lines).
4. Pixel (veto pixel): within PIX x PIX pixels around the line on the trace, the two largest S/N^2 values hold at least
   PIXEL of the positive S/N^2 (an unresolved hot pixel or cosmic ray; a real line spreads over 4-6 pixels).
5. Flux loss (flag_flux_loss): survival = the line's light in the cleaned 2D (clean.py) over its light in LINE2D. The
   light of a 2D is the sum of profile x WHT2D x 2D over all rows and LOSS_COLS columns (profile: the object's line
   image summed along the dispersion), at the column within LOSS_SHIFT of the line's where the cleaned light is
   largest; survival is 0 when LINE2D holds no positive light there, NaN without a line image or cleaned 2D. A line
   with calibrated S/N above LOSS_SNR and survival below LOSS is flagged: what remains after the cleaning removed most
   of the light, such as leftovers of streaks and of neighbours' features and misplaced neighbour models. In a blind
   check of all 40 such lines of the development and training fields, 27 were junk, 10 unsure and 3 real, and none of
   500 known [O III] emitters' lines was flagged.
Own and ambiguous lines with a veto get status vetoed; flags never change the status. Steps 1-4 are ported from
explore/line_scenarios/vetoes.py (v3) with the same arithmetic, step 5 from explore/line_significance/remainder.py.
Input: ownership.py lines.parquet and the clean.py folder. Writes lines.parquet (the input lines plus the measures
d_edge, streak, jump, pixel, survival, the flags, veto names and the new status) into a new --output-dir; redshift.py
then classifies the remaining lines. Run as python -m grism_postproc.vetoes.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, images, memory, redshift
from . import instrument as inst

EDGE = 20                 # columns: template half width 15 + fit margin 5
STREAK, LIGHT = 0.6, 0.1  # flux share outside the light rows; light rows reach this share of the profile's peak
JUMP, CONT_MIN = 0.5, 3.0  # relative continuum change across the line; continuum S/N per column of the brighter side
PIX, PIXEL = 7, 0.8       # pixel box; share of positive S/N^2 in the two largest pixels
LOSS_SNR, LOSS = 10.0, 0.5  # flux loss: lines above this calibrated S/N keeping less than this share of their light
LOSS_COLS, LOSS_SHIFT = 3, 2  # columns summed for a line's light; columns searched each side of the line's column


def light(d, w, prof):
    """Step 5: the profile- and weight-weighted light of 2D d, summed over LOSS_COLS columns centred on each column."""
    return np.convolve((prof[:, None] * w * d).sum(0), np.ones(LOSS_COLS), "same")


def survival(kept, line, c):
    """Step 5: the share of the LINE2D light (line, from light()) that the cleaned 2D keeps (kept) near column c."""
    near = np.arange(max(c - LOSS_SHIFT, 0), min(c + LOSS_SHIFT + 1, len(kept)))
    k = near[np.argmax(kept[near])]
    return float(kept[k] / line[k]) if line[k] > 0 else 0.0


def measures(job):
    """Per line of one object t (columns): (t, column, distance to the data ends, streak share, continuum jump, pixel
    share, survival)."""
    t, cols, clean_dir = job
    r = config.OBJ.loc[t]
    S, L, Wt, _, _ = images.spectrum(r.spectrum_2d)
    ok = np.isfinite(S) & np.isfinite(L) & np.isfinite(Wt) & (Wt > 0)
    L0, w = np.where(ok, L, 0.0), np.where(ok, Wt, 0.0)
    sn = L0 * np.sqrt(w)
    data = np.flatnonzero(ok[inst.TRACE_ROWS].any(0))
    n = ok[inst.TRACE_ROWS].sum(0)
    cont = np.where(n > 0, (np.where(ok, S - L, 0.0) * np.sqrt(w))[inst.TRACE_ROWS].sum(0) / np.sqrt(np.maximum(n, 1)),
                    np.nan)
    try:
        prof = images.line_image(r, *images.image(r.image)).sum(1)
        rows = np.convolve(prof >= LIGHT * prof.max(), np.ones(3), "same") > 0
    except ValueError:                                                  # no line image: streak not measured
        prof = rows = None
    try:
        with np.load(Path(clean_dir) / "objects" / f"{t}_clean.npz") as z:
            cleaned = np.where(ok, z["clean"], 0.0)
    except OSError:                                                     # no cleaned 2D: survival not measured
        cleaned = None
    kept, line = (light(cleaned, w, prof), light(L0, w, prof)) if prof is not None and cleaned is not None else (None,
                                                                                                              None)
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                 # all-NaN continuum sides
        for x in cols:
            c = int(round(x))
            d_edge = float(min(x - data.min(), data.max() - x)) if len(data) else np.nan
            band = np.clip(L0[:, max(c - 1, 0):c + 2].sum(1), 0, None)
            streak = float(band[~rows].sum() / band.sum()) if rows is not None and band.sum() > 0 else np.nan
            left, right = cont[max(c - 15, 0):max(c - 4, 0)], cont[c + 5:c + 16]
            cl, cr = (np.nanmedian(v) if np.isfinite(v).any() else np.nan for v in (left, right))
            top = np.nanmax([abs(cl), abs(cr)])
            jump = float(abs(cl - cr) / top) if np.isfinite(top) and top >= CONT_MIN else 0.0
            box = sn[inst.TRACE_ROW - PIX // 2:inst.TRACE_ROW + PIX // 2 + 1, max(c - PIX // 2, 0):c + PIX // 2 + 1]
            pos = np.sort(np.clip(box, 0, None).ravel() ** 2)
            pixel = float(pos[-2:].sum() / pos.sum()) if pos.sum() > 0 else np.nan
            kept_share = survival(kept, line, c) if kept is not None else np.nan
            out.append((t, x, d_edge, streak, jump, pixel, kept_share))
    return out


def vetoes(cfg_path, lines, mags, clean_dir, workers=1):
    """The lines with measures, flags, vetoes and status vetoed (steps 1-5); mags: detection-band mag by id;
    clean_dir: the clean.py folder."""
    with Pool(workers, initializer=config.setup, initargs=(cfg_path,)) as pool:
        m = [r for o in pool.map(measures, [(int(t), g.column.tolist(), str(clean_dir)) for t, g in
                                            lines.groupby("id")], chunksize=16) for r in o]
    d = lines.merge(pd.DataFrame(m, columns=["id", "column", "d_edge", "streak", "jump", "pixel", "survival"]),
                    on=["id", "column"], how="left")
    zo, zl, _ = redshift.redshifts(lines, mags)
    partnered = (zl.set_index("line_id").identity.reindex(d.line_id).notna().to_numpy()
                 & (zo.set_index("id").n_explained.reindex(d.id).to_numpy() >= 2))
    d["flag_edge"], d["flag_streak"] = d.d_edge < EDGE, d.streak >= STREAK
    d["flag_flux_loss"] = (d.cal_snr > LOSS_SNR) & (d.survival < LOSS)
    veto = {"boundary": (d.jump >= JUMP) & ~partnered, "pixel": d.pixel >= PIXEL}
    d["veto"] = [";".join(k for k, v in veto.items() if v.iloc[i]) for i in range(len(d))]
    d["status"] = np.where((d.veto != "") & d.status.isin(["own", "ambiguous"]), "vetoed", d.status)
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--lines", type=Path, required=True, help="ownership.py lines.parquet")
    ap.add_argument("--clean", type=Path, required=True, help="clean.py output folder (the cleaned 2D spectra)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.output_dir.exists():
        print(f"refusing to overwrite {a.output_dir}", file=sys.stderr)
        return 1
    memory.guard(config.load(a.config)["run"]["max_memory_gb"])
    cfg, obj = config.setup(a.config)
    d = vetoes(cfg["path"], pd.read_parquet(a.lines), obj.mag, a.clean, a.workers)
    a.output_dir.mkdir(parents=True)
    d.to_parquet(a.output_dir / "lines.parquet", index=False)
    print("vetoed lines:", int((d.status == "vetoed").sum()), "of", len(d), " flags edge / streak / flux loss:",
          int(d.flag_edge.sum()), "/", int(d.flag_streak.sum()), "/", int(d.flag_flux_loss.sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
