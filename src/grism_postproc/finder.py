"""Line finder on the 2D grism spectrum: the target's emission-line candidates, each with the tests that separate real
lines from noise, wiggles, bands, edges and neighbours' lines (no classifier).

1. Line images, two shapes: "galaxy" = the object's line image (images.line_image) with the share of module-B
   exposures mirrored left-right (module B disperses the other way); "compact" = the same light summed into one
   column (its cross-dispersion profile), blurred by the grism line spread function LSF. Each is blurred along the
   dispersion for each velocity width of FWHMS (at LAMBDA_C), unit sum.
2. Scan: at every column the weighted least-squares S/N of ONE line image with a local constant and column slope over
   the window from the image's edge - MARGIN to its edge + MARGIN, on all rows, weighted by WHT2D (sums from 2D
   correlations and prefix sums, so every column at once). The largest S/N per column over shapes and widths is kept;
   candidates are its local maxima above SNR_MIN (formal), at least MIN_SEP columns apart.
3. Calibrated S/N (cal): the formal S/N divided by the robust scatter (1.4826 x median absolute deviation) of the
   same S/N curves at random columns of random targets (calibrate.py), per survey, shape and width: WHT2D understates
   the noise, so the formal S/N is 1.2-1.8 times too high.
4. Tests, each with the candidate's own shape and width:
   a. Local structure (noise, wiggles, bands): the standard deviation of the same S/N curve in the sidebands, SIDEBAND
      columns away on both sides; local_sig = S/N / that scatter. When brighter accepted lines leave fewer than 10
      sideband columns (a line inside a doublet or triplet), the noise scale of step 3 is used (local_sig = cal).
      Candidates are tested from the highest calibrated S/N down. A candidate is accepted when cal > CAL_MIN and
      local_sig > LOCAL_MIN; the columns that an accepted line reaches (its line image and background window overlap
      the candidate's: |dx| <= both template half-widths + MARGIN) are removed from later candidates' sidebands, so
      that a real line does not count as structure around its neighbours ([O III] 4960 next to 5008). Peaks that are
      not accepted stay in the sidebands: they are the structure.
   b. Trace (neighbours' lines and off-trace bands): the line image is shifted by -ROWS..+ROWS rows and refitted at
      the candidate's column (row_snr); row_shift = the shift of largest S/N, row0_ratio = S/N without shift /
      largest S/N (1 for a line on the target's trace; a neighbour's line prefers its own rows).
   c. Coverage (edges): at least COVER_MIN of the line image's light falls on columns that have data.
   d. Width (bands): width_kms = the velocity FWHM of FIT_KMS whose line image gives the largest S/N within
      +-FIT_SHIFT columns of the candidate; broad_gain = that S/N / the S/N at 0 km/s. Broad when width_kms >=
      BROAD_KMS. Being measured with the galaxy's own image, the width does not grow with the galaxy's size.
   e. Dipole (wiggles and band edges): within 2 x peak_fwhm of the candidate (peak_fwhm = full width at half maximum
      of its own S/N curve, columns), the deepest negative value of that curve minus the curve that a noiseless line
      of the same shape and width at the candidate gives (its own negative sidelobes from the background fit);
      calibrated (dip), with the width of that negative peak at half depth (dip_width) and its offset (dip_offset).
      Columns within the reach of a brighter accepted line are left out (its sidelobes and the shoulders that a
      median-filter continuum subtraction leaves around bright lines). A dipole when dip > DIP_MIN, dip > DIP_RATIO x
      cal and dip_width >= DIP_WIDTH (not a noise spike).
   f. Crowding (band-like spectra): n_pos = the number of candidates with cal > CAL_MIN in the spectrum; crowded when
      > N_MAX.
5. line = accepted, row0_ratio >= ROW_MIN and covered: a real line of the target. Tests d-f are flags (broad, dipole,
   crowded; computed for cal > CAL_MIN) that lines.py applies.
Also stored, as ranker inputs: the row profile (row_snr), the candidate's own S/N curve every NEAR[1] columns within
+-NEAR[0] (curve_near; NaN off the grid) and that curve's median over the spectrum (curve_median), the numbers of
candidates with cal > 3 (n_pos3) and in all (n_cand), and the target's continuum brightness: the median S/N per
pixel of SPEC2D on the trace rows within +-CONT_HALF columns (cont_snr).
With --negate LINE2D is negated: a null in which every candidate is junk (the ranker's label 0). With --source the
cleaned 2D of clean.py replaces LINE2D. Writes candidates.parquet (and errors.csv) into a new --output-dir.
Run as python -m grism_postproc.finder.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, signal

from . import config, images, memory
from .instrument import C_KMS, DWAVE, TRACE_ROWS

FWHMS = (0.0, 300.0, 1000.0)      # km/s: velocity FWHMs of the scan's line images
SHAPES = ("galaxy", "compact")    # line image shapes (step 1)
LSF = 0.95                        # columns: Gaussian sigma of the grism line spread function (compact shape)
LAMBDA_C = 3.55e4                 # A: wavelength at which a velocity width is converted to columns
MARGIN = 5                        # columns of background beyond a line image's edges
SNR_MIN = 3.0                     # formal S/N of recorded candidates
MIN_SEP = 15                      # columns between candidates (one line seen by both shapes counts once)
SIDEBAND = (20, 80)               # columns: inner and outer distance of the local-structure sidebands
ROWS = 8                          # largest row shift of the line image (rows)
CAL_MIN = 5.0                     # calibrated S/N of an accepted line
LOCAL_MIN = 4.0                   # local_sig of an accepted line
ROW_MIN = 0.8                     # row0_ratio of a line on the target's trace (lines one row off keep >= 0.8)
NEAR = (40, 4)                    # columns: half-width and step of the stored S/N curve around each candidate
FIT_KMS = (0.0, 150.0, 300.0, 500.0, 700.0, 1000.0, 1500.0, 2000.0, 3000.0)   # km/s: FWHMs of the width fit
FIT_SHIFT = 2                     # columns: centre range of the width fit around the candidate
BROAD_KMS = 1000.0                # km/s: fitted velocity width of a broad feature
DIP_MIN = 3.0                     # calibrated depth of a dipole's negative peak
DIP_RATIO = 0.5                   # and its depth relative to the line's calibrated S/N
DIP_WIDTH = 3.0                   # columns: smallest width of a dipole's negative peak (an unresolved line's)
N_MAX = 10                        # candidates with cal > CAL_MIN in a band-like spectrum
CONT_HALF = 20                    # columns: half-width of the continuum-brightness window
COVER_MIN = 0.99                  # share of the line image's light on columns with data (coverage test)
STEP_A = DWAVE * 1e4              # A per column


def template(M, share_b, shape, fwhm, dl):
    """Line image for one shape and velocity width (step 1), unit sum; returns the kernel and its centre column."""
    img = (1.0 - share_b) * M + share_b * M[:, ::-1]
    sig = fwhm / C_KMS * LAMBDA_C / (2.354820045 * dl)
    if shape == "compact":
        img = np.pad(img.sum(1, keepdims=True), ((0, 0), (img.shape[1] // 2, img.shape[1] // 2)))
        sig = np.hypot(sig, LSF)
    pad = int(np.ceil(3 * sig)) + 1
    img = np.pad(img, ((0, 0), (pad, pad)))
    if sig > 0:
        img = ndimage.gaussian_filter1d(img, sig, axis=1, mode="constant", truncate=3.0)
    return img / img.sum(), img.shape[1] // 2


def correlate(image, kernel, centre):
    """sum over rows and kernel columns j of image[row, x + j - centre] * kernel[row, j], for every column x."""
    padded = np.pad(image, ((0, 0), (centre, kernel.shape[1] - 1 - centre)))
    return signal.correlate(padded, kernel, mode="valid", method="fft")[0]


def line_set_fit(sums, prefix, positions, weights, half):
    """S/N, chi2 gain and amplitude of a line set (positions in columns, relative amplitudes) with a local constant
    and slope (step 2)."""
    ncol = len(prefix["w"]) - 1
    lo, hi = (np.nan_to_num(f(positions, 0)) for f in (np.min, np.max))   # off-grid lines: masked below (no sum)
    a = np.clip(np.floor(lo) - half - MARGIN, 0, ncol - 1).astype(int)
    b = np.clip(np.ceil(hi) + half + MARGIN, 0, ncol - 1).astype(int)
    m, u = 0.5 * (a + b), np.maximum(0.5 * (b - a), 1.0)
    box = {k: v[b + 1] - v[a] for k, v in prefix.items()}
    s11, s1u = box["w"], (box["wc"] - m * box["w"]) / u
    suu = (box["wcc"] - 2 * m * box["wc"] + m * m * box["w"]) / u ** 2
    s1d, sud = box["d"], (box["dc"] - m * box["d"]) / u
    cols = np.arange(ncol)
    at = {k: [np.interp(x, cols, v, left=np.nan, right=np.nan) for x in positions] for k, v in sums.items()}
    sdd_, sDD = sum(r * t for r, t in zip(weights, at["Td"])), sum(r * r * t for r, t in zip(weights, at["TT"]))
    sD1 = sum(r * t for r, t in zip(weights, at["T1"]))
    sDu = sum(r * (k + (x - m) * t) / u for r, k, x, t in zip(weights, at["Tk"], positions, at["T1"]))
    det = s11 * suu - s1u ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        c = sdd_ - (sD1 * (suu * s1d - s1u * sud) + sDu * (s11 * sud - s1u * s1d)) / det
        v = sDD - (sD1 ** 2 * suu - 2 * sD1 * sDu * s1u + sDu ** 2 * s11) / det
        ok = (det > 0) & (v > 0) & (sD1 > 0)
        snr = np.where(ok, c / np.sqrt(np.where(ok, v, 1.0)), np.nan)
        amp = np.where(ok, c / np.where(ok, v, 1.0), np.nan)
    return snr, np.where(ok & (snr > 0), snr ** 2, 0.0), amp


def curves(L, W, M, share_b):
    """Per shape and width: the template, its centre, the single-line S/N curve over all columns and its sums."""
    valid = np.isfinite(L) & np.isfinite(W) & (W > 0)
    w, d = np.where(valid, W, 0.0), np.where(valid, L, 0.0)
    cols = np.arange(L.shape[1], dtype=float)
    prefix = {k: np.r_[0.0, np.cumsum(f.sum(0))] for k, f in
              (("w", w), ("wc", w * cols), ("wcc", w * cols ** 2), ("d", w * d), ("dc", w * d * cols))}
    out = []
    for shape in SHAPES:
        for fwhm in FWHMS:
            T, c = template(M, share_b, shape, fwhm, STEP_A)
            k = (np.arange(T.shape[1]) - c)[None, :]
            sums = {"Td": correlate(w * d, T, c), "TT": correlate(w, T * T, c), "T1": correlate(w, T, c),
                    "Tk": correlate(w, T * k, c)}
            out.append((shape, fwhm, T, c, line_set_fit(sums, prefix, [cols], [1.0], c)[0], sums))
    return out, w, d, prefix


def point_snr(T, c, x, w, d, prefix):
    """S/N of the line image T centred on integer column x, with the scan's local constant and slope (its formulas)."""
    ncol = w.shape[1]
    j = np.arange(T.shape[1]) - c + x
    keep = (j >= 0) & (j < ncol)
    Tj, wj, dj, k = T[:, keep], w[:, j[keep]], d[:, j[keep]], (np.arange(T.shape[1]) - c)[keep][None, :]
    sums = {key: np.zeros(ncol) for key in ("Td", "TT", "T1", "Tk")}
    for key, value in (("Td", wj * dj * Tj), ("TT", wj * Tj * Tj), ("T1", wj * Tj), ("Tk", wj * Tj * k)):
        sums[key][x] = value.sum()
    return float(line_set_fit(sums, prefix, [np.array([float(x)])], [1.0], c)[0][0])


def half_width(y, i, level):
    """Columns from i to where y first falls below level, on each side (linear interpolation); NaN at a gap or edge."""
    out = []
    for step in (-1, 1):
        j = i
        while 0 <= j + step < len(y) and y[j + step] >= level:
            j += step
        k = j + step
        out.append(abs(j - i) + (y[j] - level) / (y[j] - y[k]) if 0 <= k < len(y) and np.isfinite(y[k]) else np.nan)
    return out


def line_profile(T, c, x, w, sums, prefix):
    """S/N curve that a noiseless unit line of template T at column x gives with the same weights and fit."""
    ncol, cols = w.shape[1], np.arange(w.shape[1], dtype=float)
    D, j = np.zeros_like(w), np.arange(T.shape[1]) - c + x
    keep = (j >= 0) & (j < ncol)
    D[:, j[keep]] = T[:, keep]
    wd = (w * D).sum(0)
    p = dict(prefix, d=np.r_[0.0, np.cumsum(wd)], dc=np.r_[0.0, np.cumsum(wd * cols)])
    return line_set_fit(dict(sums, Td=correlate(w * D, T, c)), p, [cols], [1.0], c)[0]


def velocity_width(templates, x, w, d, prefix):
    """Best velocity FWHM (km/s) of the line images of FIT_KMS near column x, and its S/N over the 0 km/s image's."""
    xs = np.clip(np.arange(x - FIT_SHIFT, x + FIT_SHIFT + 1), 0, w.shape[1] - 1)
    snr = np.array([np.fmax.reduce([point_snr(T, c, int(xi), w, d, prefix) for xi in xs]) for T, c in templates])
    if not np.isfinite(snr).any():
        return np.nan, np.nan
    k = int(np.nanargmax(snr))
    return FIT_KMS[k], float(snr[k] / snr[0]) if snr[0] > 0 else np.nan


def coverage(T, c, x, data):
    """Share of the light of line image T centred on column x that falls on columns with data (boolean per column)."""
    j, light = np.arange(T.shape[1]) - c + x, T.sum(0)
    on = (j >= 0) & (j < len(data))
    return float(light[on][data[j[on]]].sum() / light.sum())


def dipole(a, accepted, w, prefix):
    """Depth (calibrated), width and offset (columns) of the deepest negative residual within 2 x peak_fwhm of a,
    outside the reach of brighter accepted lines."""
    x, fw, curve = a["column"], a["peak_fwhm"], a["curve"]
    prof, cols = line_profile(a["T"], a["half"], x, w, a["sums"], prefix), np.arange(len(curve))
    if not (np.isfinite(fw) and prof[x] > 0):
        return np.nan, np.nan, np.nan
    residual = curve - curve[x] * prof / prof[x]
    near = (np.abs(cols - x) <= 2 * fw) & (cols != x) & np.isfinite(residual)
    for b in accepted:
        near &= np.abs(cols - b["column"]) > a["half"] + MARGIN + b["half"]
    if not near.any():
        return np.nan, np.nan, np.nan
    j = int(cols[near][np.argmin(residual[near])])
    depth = -residual[j]
    return depth * a["cal"] / a["snr"], sum(half_width(-residual, j, depth / 2)) if depth > 0 else 0.0, j - x


def candidates(L, W, M, share_b, wave, scale, cont):
    """Candidate lines of one 2D spectrum with their calibrated S/N, tests and decisions; scale[(shape, fwhm)], cont =
    continuum brightness per column (cont_snr)."""
    per, w, d, prefix = curves(L, W, M, share_b)
    snr = np.stack([p[4] for p in per])                     # (shape x width, column)
    best_i = np.nanargmax(np.where(np.isfinite(snr), snr, -np.inf), 0)
    best = np.take_along_axis(snr, best_i[None], 0)[0]
    g = np.nan_to_num(best, nan=-np.inf)
    peak = np.flatnonzero((g >= SNR_MIN) & (g >= np.r_[-np.inf, g[:-1]]) & (g > np.r_[g[1:], -np.inf]))
    chosen = []
    for i in peak[np.argsort(-g[peak], kind="stable")]:
        if all(abs(i - j) >= MIN_SEP for j in chosen):
            chosen.append(int(i))
    cols, data, shifts, out = np.arange(L.shape[1]), w.sum(0) > 0, np.arange(-ROWS, ROWS + 1), []
    offsets = np.arange(-NEAR[0], NEAR[0] + 1, NEAR[1])
    fit = {shape: [template(M, share_b, shape, v, STEP_A) for v in FIT_KMS] for shape in SHAPES}
    centre = M.shape[0] // 2                                  # row of the object in its line image
    for i in chosen:
        shape, fwhm, T, c, curve, sums = per[best_i[i]]
        rows = np.arange(T.shape[0]) - centre
        by_row = np.array([point_snr(np.roll(T, s, 0) * (np.abs(rows - s)[:, None] <= centre), c, i, w, d, prefix)
                           for s in shifts])
        on_row = np.isfinite(by_row).any() and np.nanmax(by_row) > 0
        out.append(dict(column=i, wavelength_a=float(wave[i]) * 1e4, snr=float(best[i]),
                        cal=float(best[i] / scale[shape, fwhm]), shape=shape, fwhm_kms=fwhm, half=c, curve=curve,
                        row_snr=by_row.tolist(), row_shift=int(shifts[np.nanargmax(by_row)]) if on_row else 0,
                        row0_ratio=float(by_row[ROWS] / np.nanmax(by_row)) if on_row else np.nan,
                        covered=bool(coverage(T, c, i, data) >= COVER_MIN),
                        curve_near=np.interp(i + offsets, cols, curve, left=np.nan, right=np.nan).tolist(),
                        curve_median=float(np.nanmedian(curve)), peak_fwhm=sum(half_width(curve, i, best[i] / 2)),
                        cont_snr=float(cont[i]), T=T, sums=sums))
        width = velocity_width(fit[shape], i, w, d, prefix) if out[-1]["cal"] > CAL_MIN else (np.nan, np.nan)
        out[-1].update(width_kms=width[0], broad_gain=width[1])
    accepted = []
    for a in sorted(out, key=lambda a: -a["cal"]):
        dist = np.abs(cols - a["column"])
        side = (dist >= SIDEBAND[0]) & (dist <= SIDEBAND[1]) & np.isfinite(a["curve"])
        for b in accepted:
            side &= np.abs(cols - b["column"]) > a["half"] + MARGIN + b["half"]
        a["scatter"] = float(np.std(a["curve"][side])) if side.sum() >= 10 else a["snr"] / a["cal"]
        a["local_sig"] = a["snr"] / a["scatter"] if a["scatter"] > 0 else np.nan
        dip = dipole(a, accepted, w, prefix) if a["cal"] > CAL_MIN else (np.nan,) * 3
        a["dip"], a["dip_width"], a["dip_offset"] = dip
        a["accepted"] = bool(a["cal"] > CAL_MIN and a["local_sig"] > LOCAL_MIN)
        a["line"] = bool(a["accepted"] and a["row0_ratio"] >= ROW_MIN and a["covered"])
        if a["accepted"]:
            accepted.append(a)
    n_pos, n_pos3 = sum(a["cal"] > CAL_MIN for a in out), sum(a["cal"] > 3 for a in out)
    for a in out:
        a.update(n_pos=n_pos, n_pos3=n_pos3, n_cand=len(out), broad=bool(a["width_kms"] >= BROAD_KMS),
                 crowded=n_pos > N_MAX,
                 dipole=bool(a["dip"] > DIP_MIN and a["dip"] > DIP_RATIO * a["cal"] and a["dip_width"] >= DIP_WIDTH))
    return [{k: v for k, v in a.items() if k not in ("half", "curve", "T", "sums")} for a in out]


def scales(calibration):
    """Robust scatter of the formal S/N curves per (survey, shape, width), from calibrate.py's noise samples."""
    s = pd.read_parquet(Path(calibration) / "noise.parquet").dropna(subset=["snr"])
    return s.groupby(["survey", "shape", "fwhm_kms"]).snr.agg(
        lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))).to_dict()


def continuum(S, W):
    """Continuum brightness per column: median S/N per pixel of SPEC2D on the trace rows within +-CONT_HALF columns."""
    with warnings.catch_warnings():                                  # columns without data give NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        trace = np.nanmedian(np.where(W > 0, S * np.sqrt(np.clip(W, 0, None)), np.nan)[TRACE_ROWS], 0)
        return np.array([np.nanmedian(trace[max(i - CONT_HALF, 0):i + CONT_HALF + 1]) for i in range(len(trace))])


def object_candidates(job):
    """All candidates of one object (none without a line image), or (id, error) when it fails."""
    t, clean, negate, scale = job
    try:
        r = config.OBJ.loc[t]
        S, L, W, header, modules = images.spectrum(r.spectrum_2d)
        wave = float(header["WAVE_1"]) + float(header["D_WAVE"]) * np.arange(L.shape[1])
        cont = continuum(S, W)
        if clean is not None:
            with np.load(clean) as z:
                L = z["clean"].astype(float)
        data, hdr = images.image(r.image)
        try:
            M = images.line_image(r, data, hdr)
        except ValueError:
            return []
        found = candidates(-L if negate else L, W, M, float(np.mean(modules == "B")), wave, scale, cont)
        return [dict(id=t, **c) for c in found]
    except Exception as e:                                            # noqa: BLE001 (one object; recorded)
        return (t, f"{type(e).__name__}: {e}")


def target_ids(obj, ids=None):
    """Ids of the targets with a 2D spectrum (all, or those of the CSV file ids with column id), in id order."""
    t = obj[obj.target & (obj.spectrum_2d != "")]
    if ids is not None:
        t = t[t.index.isin(pd.read_csv(ids).id)]
    return t.index.sort_values().tolist()


def find(cfg_path, calibration, ids=None, negate=False, source=None, workers=8):
    """Candidates (DataFrame) and per-object errors (DataFrame) of the targets."""
    cfg, obj = config.setup(cfg_path)
    scale = scales(calibration)
    clean = {int(p.name.split("_")[0]): p for p in Path(source).rglob("*_clean.npz")} if source else {}
    jobs = [(t, clean.get(t), negate, {k[1:]: v for k, v in scale.items() if k[0] == obj.survey[t]})
            for t in target_ids(obj, ids)]
    rows, errors = [], []
    with Pool(workers, initializer=config.setup, initargs=(cfg_path,)) as pool:
        for res in pool.imap(object_candidates, jobs, chunksize=8):
            (errors.append(res) if isinstance(res, tuple) else rows.extend(res))
    return pd.DataFrame(rows), pd.DataFrame(errors, columns=["id", "error"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, required=True, help="calibrate.py output folder")
    ap.add_argument("--negate", action="store_true", help="negate LINE2D (null run)")
    ap.add_argument("--source", type=Path, help="clean.py output folder: search its cleaned 2D instead of LINE2D")
    ap.add_argument("--ids", type=Path, help="CSV with column id: only these targets")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.output_dir.exists():
        print(f"refusing to overwrite {a.output_dir}", file=sys.stderr)
        return 1
    memory.guard(config.load(a.config)["run"]["max_memory_gb"])
    out, errors = find(a.config, a.calibration, a.ids, a.negate, a.source, a.workers)
    a.output_dir.mkdir(parents=True)
    out.to_parquet(a.output_dir / "candidates.parquet", index=False)
    errors.to_csv(a.output_dir / "errors.csv", index=False)
    print(f"{out.id.nunique() if len(out) else 0} objects with candidates, {len(out)} candidates, "
          f"{int(out.line.sum()) if len(out) else 0} lines; {len(errors)} errors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
