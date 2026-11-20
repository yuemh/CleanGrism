"""Line list: the finder's candidates judged real, each tested as [O III] and He I with forced line-set fits, with a
per-line class and the cleaning's decision at the line (line physics only, no classifier).

1. Selection: candidates that pass the finder's cuts (line, not broad, no dipole, not crowded), are not flagged by the
   optional ranker (artifact > t_free; candidates without a score are kept) and have an observed equivalent width >=
   EW_MIN: line amplitude / the continuum per column under it (SPEC2D - LINE2D weighted by the object's line-image
   row profile, median over +-EW_HALF columns, +-3 excluded), so that residual spikes of a bright continuum (a few A)
   are not lines; lines on a continuum <= 0 have no EW and are kept. At most MAX_ANCHORS lines per object, by
   calibrated S/N.
2. Anchor: each selected line's centre is refined to 0.1 column (largest fitted S/N within +-1 column), and the lines
   that its redshift predicts are fitted together with its own line image (shape and width), free amplitudes and a
   local constant and slope (lines closer than a line image in one window, a distant line in its own), weighted by
   WHT2D, errors times the anchor template's calibration factor: O3 = [O III] 5008 (anchor) with 4960, and H-beta;
   HeI = He I 10833 (anchor) with Pa-gamma 10941.
2b. Copy test of the line taken as [O III] 5008: the 4960 line must be a copy of it, 2.98 times fainter, with the
   same 2D shape. Windows: columns within +-COPY_HALF of the line and of the predicted 4960, on the object's light rows
   (its line image's row profile >= 10% of its peak, +-1 row), each row's median COPY_BG columns away subtracted,
   variances from WHT2D rescaled so that pixels off the trace scatter by 1. The window of the line is moved to the
   4960 window by linear interpolation, with an extra shift of up to COPY_SHIFTS columns, and scaled by a fitted
   factor; o3_mismatch = (chi2 - dof) / sqrt(2 dof) of the remainder (each pixel's contribution capped at COPY_CAP^2),
   o3_unexplained = the remainder's excess chi2 / the 4960 window's own excess chi2 (the share of the signal there
   that is not a copy). o3_testable: both windows lie on the 2D with at least COPY_VALID of their pixels valid.
   o3_consistent: testable, the 4960 amplitude not above the 5008 amplitude, and not (o3_mismatch >= MISMATCH and
   o3_unexplained >= UNEXPLAINED).
3. Line class, in order: neighbour (the cleaning gave the line to a neighbour: decision subtract within +-2 columns
   on the trace rows); O3+Hb (o3_consistent, and 4960 detected at >= DETECT sigma, fainter than 5008 and within
   RATIO_SIGMA sigma plus RATIO_SYS of 5008 / 2.98); HeI+Pag (Pa-gamma >= HEI_DETECT sigma and fainter than He I); Ha
   (o3_testable, and [O III] excluded: the predicted 4960 would be detected but is weaker than the agreement range; by
   elimination); single.
4. Object class (objects.parquet, kept for reference; redshift.py gives the final classes): among its lines that are
   not a neighbour's, the first O3+Hb, else HeI+Pag, else the class of its brightest line.
5. Line table (lines.parquet, one row per selected line, ranked by calibrated S/N within the object): line_id = id x
   10 + rank, the refined column and wavelength, the finder's measures, the ranker's score, class, redshift of the
   class, the fit S/N values and amplitudes, the copy test, and ownership = the cleaning's decision name at the line.
With --negate (and the negated finder run) LINE2D is negated: the classes found measure how often each arises by
chance. Writes lines.parquet, anchors.parquet (every tested anchor), objects.parquet, passed_cuts.parquet (every
candidate that passed the cuts and the ranker, with its EW) and errors.csv into a new --output-dir. Run as
python -m grism_postproc.lines.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, finder, images, memory, scene
from . import instrument as inst

EW_MIN = 5.0              # A: smallest observed equivalent width of a selected line
EW_HALF = 15              # columns around a line for its continuum level (+-3 excluded)
MAX_ANCHORS = 5           # selected lines tested as anchors per object
DETECT = 2.0              # sigma: an [O III] 4960 partner is detected
HEI_DETECT = 4.0          # sigma: Pa-gamma detected (the pair test passes on 0.6% of junk lines, 2.4% of real ones)
RATIO_SIGMA = 3.0         # sigma: statistical tolerance of the [O III] 4960 amplitude
RATIO_SYS = 0.3           # and systematic tolerance, as a share of the predicted 4960 amplitude
O3_RATIO = 1 / 2.98       # [O III] 4960 / 5008
COPY_HALF = 8             # columns on each side of 5008 and 4960 compared by the copy test
COPY_BG = (10, 30)        # columns: inner and outer distance of each row's background (copy test)
COPY_SHIFTS = np.arange(-1.5, 1.51, 0.25)   # columns: extra shifts of the 5008 window tried by the copy test
COPY_CAP = 5.0            # sigma: largest contribution of one pixel to o3_mismatch
COPY_VALID = 0.9          # share of valid pixels both copy-test windows need
MISMATCH, UNEXPLAINED = 8.0, 0.85   # a 4960 window this different from the 5008 copy rules out [O III]
SETS = {"O3": ((5008.240, 4960.295), (4862.683,)),           # rest wavelengths (A); lines fitted together are
        "HeI": ((10833.3, 10941.09),)}                          # grouped, anchor first
SUBTRACT = 1              # cleaning decision code: the light was given to a neighbour
PRIORITY = ("O3+Hb", "HeI+Pag")   # line classes that identify an object first
DECISION = {0: "own", 1: "neighbour", 2: "own", 3: "unexplained", 4: "ambiguous", 5: "continuum_leftover",
            6: "blended"}         # cleaning decision codes (clean.py) and their names in the line table
REST_HA = 6564.61         # A: H-alpha (vacuum)


def column(wavelength):
    """Fractional column of an observed wavelength (A)."""
    return (wavelength - (inst.WAVE0_A, inst.DWAVE_A)[0]) / (inst.WAVE0_A, inst.DWAVE_A)[1]


def fit_set(L, w, T, c, xs):
    """Joint weighted least-squares amplitudes and formal errors of line images T (centre c) at fractional columns xs,
    with a constant and a column slope over the window spanning them; NaN for a line without data."""
    nrow, ncol, k = L.shape[0], L.shape[1], np.arange(T.shape[1])
    lo = max(int(np.floor(min(xs))) - c - finder.MARGIN, 0)
    hi = min(int(np.ceil(max(xs))) + T.shape[1] - 1 - c + finder.MARGIN, ncol - 1)
    cols = np.arange(lo, hi + 1)
    nan = np.full(len(xs), np.nan)
    if len(cols) < 3:
        return nan, nan.copy()
    imgs = [np.array([np.interp(cols, x - c + k, T[r], left=0.0, right=0.0) for r in range(nrow)]).ravel()
            for x in xs]
    A = np.stack(imgs + [np.ones(nrow * len(cols)), np.tile((cols - cols.mean()) / len(cols), nrow)], 1)
    wv, y = w[:, cols].ravel(), L[:, cols].ravel()
    has = (A[:, :len(xs)] ** 2 * wv[:, None]).sum(0) > 0
    A = A[:, np.r_[np.flatnonzero(has), len(xs), len(xs) + 1]]
    N = A.T @ (A * wv[:, None])
    if np.linalg.matrix_rank(N) < N.shape[0]:
        return nan, nan.copy()
    cov = np.linalg.inv(N)
    p = cov @ (A.T @ (wv * y))
    amp, err = nan.copy(), nan.copy()
    amp[has], err[has] = p[:has.sum()], np.sqrt(np.diag(cov))[:has.sum()]
    return amp, err


def o3_copy(dn, var, rows, x5, x4):
    """Copy test (step 2b) of the window around column x5 against the window around x4 in the image dn (NaN where
    invalid) with pixel variances var: (testable, o3_mismatch, o3_unexplained, scale, shift)."""
    ncol = dn.shape[1]
    c4 = int(round(x4)) + np.arange(-COPY_HALF, COPY_HALF + 1)
    if c4.min() < 0 or c4.max() >= ncol:
        return False, np.nan, np.nan, np.nan, np.nan

    def minus_rows(x):
        """dn minus each row's median of the valid pixels COPY_BG columns from column x."""
        dist = np.abs(np.arange(ncol) - x)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)                 # rows without valid pixels
            return dn - np.nanmedian(dn[:, (dist >= COPY_BG[0]) & (dist <= COPY_BG[1])], 1)[:, None]
    D, L5, VD = minus_rows(x4)[np.ix_(rows, c4)], minus_rows(x5), var[np.ix_(rows, c4)]
    best = None
    for shift in COPY_SHIFTS:
        x = c4 + (x5 - x4) + shift
        a = np.floor(x).astype(int)
        f = x - a
        if a.min() < 0 or a.max() + 1 >= ncol:
            continue
        P = (1 - f) * L5[np.ix_(rows, a)] + f * L5[np.ix_(rows, a + 1)]
        VP = (1 - f) ** 2 * var[np.ix_(rows, a)] + f ** 2 * var[np.ix_(rows, a + 1)]
        ok = np.isfinite(D) & np.isfinite(P) & np.isfinite(VD) & np.isfinite(VP)
        if ok.mean() < COPY_VALID:
            continue
        d_, p_, vd, vp = D[ok], P[ok], VD[ok], VP[ok]
        v = vd + vp * O3_RATIO ** 2
        scale = np.sum(d_ * p_ / v) / np.sum(p_ * p_ / v)
        res = (d_ - max(scale, 0) * p_) / np.sqrt(vd + max(scale, 0) ** 2 * vp)
        if best is None or np.sum(res ** 2) < best[0]:
            best = (float(np.sum(res ** 2)), shift, scale, res, d_ ** 2 / vd)
    if best is None:
        return False, np.nan, np.nan, np.nan, np.nan
    chi2, shift, scale, res, d2 = best
    dof = res.size - 2
    power = float(d2.sum() - d2.size)
    return (True, (float(np.sum(np.minimum(res ** 2, COPY_CAP ** 2))) - dof) / np.sqrt(2 * dof),
            (chi2 - dof) / power if power > 0 else np.nan, float(scale), float(shift))


def line_evidence(d, w, M, share_b, q, decision, copy):
    """Refined centre, line-set fits, copy test (copy: the image with NaN where invalid, pixel variances, light rows)
    and class of one selected line used as an anchor."""
    T, c = finder.template(M, share_b, q["shape"], q["fwhm_kms"], finder.step_a())
    scale = q["snr"] / q["cal"]
    shifts = np.arange(-1.0, 1.01, 0.1)
    fitted = [fit_set(d, w, T, c, [q["column"] + s]) for s in shifts]
    x_a = q["column"] + shifts[int(np.nanargmax([amp[0] / err[0] for amp, err in fitted]))]
    lam = (inst.WAVE0_A, inst.DWAVE_A)[0] + (inst.WAVE0_A, inst.DWAVE_A)[1] * x_a
    out = dict(column=q["column"], anchor_column=round(float(x_a), 2), anchor_a=round(lam, 1), cal=q["cal"],
               shape=q["shape"], fwhm_kms=q["fwhm_kms"], ew_obs_a=q["ew_obs_a"], decision=decision)
    ev = {}
    for name, groups in SETS.items():
        z_ = lam / groups[0][0] - 1
        fits_ = [fit_set(d, w, T, c, [column((1 + z_) * rest) for rest in g]) for g in groups]
        amp, err = (np.concatenate([f[i] for f in fits_]) for i in (0, 1))
        ev[name] = (amp, err * scale)
        out.update({f"{name}_z": round(z_, 4), **{f"{name}_amp{i}": v for i, v in enumerate(amp)},
                    **{f"{name}_err{i}": v * scale for i, v in enumerate(err)}})
    (o_amp, o_err), (h_amp, h_err) = ev["O3"], ev["HeI"]
    x4 = column(lam * SETS["O3"][0][1] / SETS["O3"][0][0])           # predicted [O III] 4960 column
    testable, mismatch, unexplained, copy_scale, copy_shift = o3_copy(*copy, x_a, x4)
    consistent = bool(testable and not o_amp[1] > o_amp[0]
                      and not (mismatch >= MISMATCH and unexplained >= UNEXPLAINED))
    out.update(o3_testable=testable, o3_mismatch=mismatch, o3_unexplained=unexplained, o3_copy_scale=copy_scale,
               o3_copy_shift=copy_shift, o3_consistent=consistent)
    expect = O3_RATIO * o_amp[0]
    tol = RATIO_SIGMA * np.hypot(o_err[1], O3_RATIO * o_err[0]) + RATIO_SYS * abs(expect)
    o3_ok = (consistent and o_amp[1] / o_err[1] >= DETECT and abs(o_amp[1] - expect) <= tol
             and o_amp[1] < o_amp[0])
    o3_excluded = testable and expect / o_err[1] >= DETECT and o_amp[1] < expect - tol
    hei_ok = h_amp[1] / h_err[1] >= HEI_DETECT and h_amp[0] > h_amp[1]
    cls = ("neighbour" if decision == SUBTRACT else "O3+Hb" if o3_ok else "HeI+Pag" if hei_ok
           else "Ha" if o3_excluded else "single")
    return dict(out, cls=cls, o3_ok=bool(o3_ok), o3_excluded=bool(o3_excluded), hei_ok=bool(hei_ok))


def classify_object(job):
    """The object's candidates with their EW, the evidence of its tested anchors and its class, or (id, error)."""
    t, lines, clean, negate = job
    try:
        r = config.OBJ.loc[t]
        S, L, W, _, modules = images.spectrum(r.spectrum_2d)
        M = images.line_image(r, *images.image(r.image))
        share_b = float(np.mean(modules == "B"))
        valid = np.isfinite(L) & np.isfinite(W) & (W > 0) & np.isfinite(S)
        w, d = np.where(valid, W, 0.0), np.where(valid, -L if negate else L, 0.0)
        var = np.where(valid, scene.pixel_scale(L, W, valid) ** 2 / np.where(valid, W, 1.0), np.inf)
        light = M.sum(1) >= 0.1 * M.sum(1).max()
        copy = (np.where(valid, d, np.nan), var, np.flatnonzero(np.convolve(light, np.ones(3), "same") > 0))
        prof = M.sum(1) / M.sum()
        cont = (w * np.where(valid, S - L, 0.0) * prof[:, None]).sum(0) / np.maximum(
            (w * prof[:, None] ** 2).sum(0), 1e-30)
        cols = np.arange(L.shape[1])
        for q in lines:
            T, c = finder.template(M, share_b, q["shape"], q["fwhm_kms"], finder.step_a())
            amp = fit_set(d, w, T, c, [float(q["column"])])[0][0]
            near = (np.abs(cols - q["column"]) <= EW_HALF) & (np.abs(cols - q["column"]) > 3)
            level = float(np.median(cont[near]))
            q["ew_obs_a"] = (inst.WAVE0_A, inst.DWAVE_A)[1] * amp / level if level > 0 else np.nan
        sel = sorted([q for q in lines if not q["ew_obs_a"] < EW_MIN], key=lambda q: -q["cal"])[:MAX_ANCHORS]
        out = {"id": t, "n_selected": len(sel), "n_low_ew": len(lines) - len(sel)}
        if not sel:
            return lines, [], dict(out, cls="none")
        decision = np.zeros(L.shape, int)
        if clean is not None:
            with np.load(clean) as z:
                decision = z["decision"]
        ev = [line_evidence(d, w, M, share_b, q,
                            int(decision[inst.TRACE_ROWS, max(q["column"] - 2, 0):q["column"] + 3].max()), copy)
              for q in sel]
        own = [e for e in ev if e["cls"] != "neighbour"]
        found = ([e for name in PRIORITY for e in own if e["cls"] == name] + own + ev)[0]
        keep = ("anchor_column", "anchor_a", "cal", "ew_obs_a", "decision", "O3_z", "HeI_z")
        return lines, [dict(e, id=t) for e in ev], dict(
            out, cls=found["cls"] if own else "neighbour", n_neighbour_lines=len(ev) - len(own),
            **{k: found[k] for k in keep})
    except Exception as e:                                            # noqa: BLE001 (one object; recorded)
        return (t, f"{type(e).__name__}: {e}")


def class_z(cls, o3_z, hei_z, wavelength):
    """Redshift of a class: O3+Hb from [O III] 5008, HeI+Pag from He I 10833, Ha from H-alpha; NaN otherwise."""
    return np.where(cls == "O3+Hb", o3_z, np.where(cls == "HeI+Pag", hei_z,
                                                    np.where(cls == "Ha", wavelength / REST_HA - 1, np.nan)))


def line_table(anchors, passed):
    """One row per selected line (step 5)."""
    L = anchors.merge(passed[["id", "column", "cal", "local_sig", "width_kms", "artifact"]], on=["id", "column"],
                      suffixes=("", "_finder")).sort_values(["id", "cal"], ascending=[True, False])
    L["rank"] = L.groupby("id").cumcount() + 1
    L = L.reset_index(drop=True)
    snr = lambda k: L[f"O3_amp{k}"] / L[f"O3_err{k}"]                 # noqa: E731
    lam = L.anchor_a
    out = pd.DataFrame({
        "id": L.id, "line_id": L.id * 10 + L["rank"], "rank": L["rank"], "column": L.anchor_column,
        "finder_column": L.column, "wavelength_a": lam, "cal_snr": L.cal, "local_sig": L.local_sig,
        "width_kms": L.width_kms, "ew_obs_a": L.ew_obs_a, "artifact_score": L.artifact, "line_class": L.cls,
        "z": class_z(L.cls, L.O3_z, L.HeI_z, lam),
        "z_if_o3": lam / SETS["O3"][0][0] - 1, "s5008": snr(0), "s4960": snr(1), "shb": snr(2),
        "ratio_4960_5008": L.O3_amp1 / L.O3_amp0, "s_pag": L.HeI_amp1 / L.HeI_err1,
        "ownership": L.decision.map(DECISION).fillna("own")})
    for k in ("O3_amp0", "O3_amp1", "O3_amp2", "O3_err0", "O3_err1", "O3_err2", "o3_ok", "hei_ok", "o3_testable",
              "o3_mismatch", "o3_unexplained", "o3_copy_scale", "o3_copy_shift", "o3_consistent"):
        out[k] = L[k]
    return out


def select_lines(cfg_path, candidates, scores=None, clean=None, negate=False, workers=8):
    """(line table, anchors, object classes, candidates that passed the cuts with their EW, errors)."""
    config.setup(cfg_path)
    c = pd.read_parquet(Path(candidates) / "candidates.parquet")
    c = c[c.line & ~c.broad & ~c.dipole & ~c.crowded]
    if scores is not None:
        s = pd.read_parquet(Path(scores) / "scores.parquet").query(f"run == '{'negated' if negate else 'real'}'")
        c = c.merge(s[["id", "column", "artifact", "t_free"]], on=["id", "column"], how="left")
        c = c[~(c.artifact > c.t_free)]
    else:
        c = c.assign(artifact=np.nan)
    maps = {int(p.name.split("_")[0]): p for p in Path(clean).rglob("*_clean.npz")} if clean else {}
    groups = {k: g.to_dict("records") for k, g in c.groupby("id")}
    jobs = [(t, groups[t], maps.get(t), negate) for t in sorted(groups)]
    with Pool(workers, initializer=config.setup, initargs=(cfg_path,)) as pool:
        res = pool.map(classify_object, jobs, chunksize=8)
    errors = pd.DataFrame([r for r in res if len(r) == 2], columns=["id", "error"])   # (id, error) of failures
    res = [r for r in res if len(r) == 3]
    passed = pd.DataFrame([q for ls, _, _ in res for q in ls]).drop(columns=["row_snr", "curve_near"],
                                                                       errors="ignore")
    anchors = pd.DataFrame([e for _, ev, _ in res for e in ev])
    classes = pd.DataFrame([o for _, _, o in res]).rename(columns={"cls": "best_class", "anchor_a":
                                                                   "class_line_wavelength_a"})
    classes["z_best"] = class_z(classes.best_class, classes.O3_z, classes.HeI_z, classes.class_line_wavelength_a)
    return line_table(anchors, passed), anchors, classes, passed, errors


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--candidates", type=Path, required=True, help="finder.py output folder")
    ap.add_argument("--scores", type=Path, help="ranker.py output folder (optional)")
    ap.add_argument("--clean", type=Path, help="clean.py output folder (decision maps; optional)")
    ap.add_argument("--negate", action="store_true", help="negate LINE2D (with the negated finder run)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.output_dir.exists():
        print(f"refusing to overwrite {a.output_dir}", file=sys.stderr)
        return 1
    memory.guard(config.load(a.config)["run"]["max_memory_gb"])
    tables = select_lines(a.config, a.candidates, a.scores, a.clean, a.negate, a.workers)
    a.output_dir.mkdir(parents=True)
    for name, t in zip(("lines", "anchors", "objects", "passed_cuts"), tables[:4]):
        t.to_parquet(a.output_dir / f"{name}.parquet", index=False)
    tables[4].to_csv(a.output_dir / "errors.csv", index=False)
    print(f"{len(tables[0])} lines in {tables[0].id.nunique()} objects; classes "
          f"{tables[2].best_class.value_counts().to_dict()}; {len(tables[4])} errors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
