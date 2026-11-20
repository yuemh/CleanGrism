"""Cleaning of a target's 2D spectrum: light that is not the target's is removed, the target's light is kept.

Contaminant models come only from detection-band (F356W) images, never from the grism data.
Line image. A source's line image is its own detection-band light (scene.Stamp) drawn on the 2D grid at its row
(TRACE_ROW + dy), with a fitted line width, shear (velocity gradient), row shift (<= 1.5), column shift (<= 3) and
non-negative amount. Module-A exposures show a source as in its image, module-B exposures mirrored left-right; rows
are never flipped. A 2D combining both modules is their mean: the target's own line image is both copies at the same
column, weighted by each module's share of the exposures covering that column; a neighbour's line appears twice
(module-A copy unmirrored at +dx columns, module-B copy mirrored at -dx), so each neighbour tries both copies and keeps
the better. With a trace model ([trace], traces.py), each copy's row and the neighbour's own column at the feature come
from the curved traces instead (scene.load), and so do the neighbours' rows in steps 0 and 4.
0. Streaks from bright stars, by the model named in [streaks] model (streak_models.py; replaceable). The default,
   streaks.py: for every catalogue star brighter than 16 mag within 300 rows across and 1500 columns along the
   dispersion, a test compares the 2D summed along the star's predicted streak lines with the same sums along
   mirror-image lines of the same 2D; where it detects streaks, a periodic streak model fitted without the target's
   protected rows is subtracted everywhere, and steps 1-5 run on the result.
1. Features: regions of the 3x3-smoothed S/N map above GROW_SIG containing a SEED_SIG peak and >= MIN_PIX pixels.
   Not a line (left untouched): weaker than CONT_FRAC of the continuum underneath (SPEC2D - LINE2D), or longer than
   MAX_LINE_COLS columns.
2. Fit of each line feature (window: footprint +- 8 columns; per-row background; pixels within MARGIN of the
   footprint) with the target's line image and those of the neighbours (<= BRIGHT_MAG) whose spectra cover it; a
   neighbour counts only if at least IN_WINDOW_FRAC of its line image falls in the fit. The best neighbour is taken,
   the target's and the chosen neighbours' images are refitted in turn (twice), and up to two more neighbours are added
   if each lowers chi2 by >= DCHI2 (never one on the target's trace, |dy| < CLOSE_DY). A feature that no line image
   explains (by >= DCHI2) is kept (unmodelled).
3. Decision (chi2 differences >= DCHI2 count). Off the target's rows: the neighbours' images are subtracted. On them:
   neighbours needed, target not -> subtract; both needed -> blended (neighbours' part subtracted); target only ->
   target; neither -> ambiguous. A neighbour on the target's trace never takes light from a feature on the trace: such
   a feature is ambiguous (kept), although farther neighbours needed on top are subtracted.
4. Continuum bands (bands.py): leftovers of the neighbours' continuum subtraction, fitted off the target's rows and
   decided features, filled across the target's rows from the rows just outside.
5. A smooth 2D spline surface (knots every 15 columns and 4 rows, curvature penalty 3) fitted off the target's
   protected rows (where its line image reaches SURFACE_PROTECT of its peak) and decided features; across those rows a
   straight line per column through the 3 rows on each side.
Clean 2D = LINE2D - streak model - subtracted line images - band model - surface; nothing masked, weights unchanged.
Ported from explore/ownership/simple/simple_clean.py (v16s, the production cleaning) with the same arithmetic; the
decisions at the original line scenarios, the review pages and the injection test of that script are left out.
Writes, per target, objects/<id>_clean.npz (decision map, int8, codes DECISIONS; the clean 2D, the subtracted line
model and the streak model, float32; with --full also the band model and the surface), and features.parquet (one
row per feature: decision, fit chi-squares, main neighbour best_N), bands.parquet and streaks.parquet (one row per
target) and errors.csv into a new --output-dir. Run as python -m grism_postproc.clean.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy import ndimage
from scipy.optimize import nnls

from . import bands, config, memory, scene, traces
from . import instrument as inst
from .streak_models import remove as remove_streaks

SEED_SIG, GROW_SIG, MIN_PIX = 7.0, 3.0, 8      # feature detection, in units of the smoothed map's noise
CONT_FRAC, MAX_LINE_COLS = 0.10, 60           # not a line: weaker than 10% of the continuum underneath, or longer
BRIGHT_MAG = 26.5                             # neighbours that can own a line (the only ones loaded)
DCHI2 = 25.0                                  # a model component counts when it lowers chi2 by this much
IN_WINDOW_FRAC = 0.5                          # share of a neighbour's line image that must fall in the fit
CLOSE_DY = 3.0                                # a neighbour this close to row 15 can land on the target's trace
MARGIN = 3                                    # fit pixels: footprint dilated by 3
WIDTHS = (0.5, 1.2, 2.5, 5.0)                 # line widths (columns, Gaussian sigma)
SHEARS = (-0.25, 0.0, 0.25)                   # columns per row
RSH = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)  # row shifts
COLSH = np.arange(-3.0, 3.01, 1.0)            # column shifts
BAND_SIGMA = 3.0                              # band model: columns around a column that predict its band
SURFACE = (15.0, 4.0, 3.0)                    # spline knots in columns, knots in rows, curvature penalty
SURFACE_PROTECT = 0.02                        # surface: rows where the target's line image reaches 2% of its peak
DECISIONS = {0: "none", 1: "subtract", 2: "target", 3: "unmodelled", 4: "ambiguous", 5: "untouched", 6: "blended"}
CODE = {name: code for code, name in DECISIONS.items()}


def load(t, keep=None):
    """Target t's scene (scene.load) with its neighbours brighter than BRIGHT_MAG (or those for which keep(id) is
    true), placed along curved traces with a trace model, and its per-column module-A share when it has exposures of
    both modules (wA_col, else None)."""
    mags = config.OBJ.mag
    inp = scene.load(t, keep=keep or (lambda i: mags.get(i, np.nan) <= BRIGHT_MAG),
                     copies=traces.copies if traces.enabled() else None)
    inp["wA_col"] = scene.module_a_share(inp["T"]["path"]) if inp["T"]["module"] == "mixed" else None
    return inp


def weights(T):
    """Pixel weights: WHT2D on valid pixels, scaled so that the off-trace S/N scatters by 1."""
    return np.where(T["valid"], T["W"], 0.0) / scene.pixel_scale(T["L"], T["W"], T["valid"]) ** 2


def target_rows(inp):
    """The target's row profile, its rows (within 2 of the trace or where the profile reaches 10% of its peak) and its
    protected rows (also where its F356W surface profile, the same for both modules, reaches SURFACE_PROTECT of its
    peak)."""
    prof = np.abs(np.asarray(inp["tgp"][0](np.arange(inst.NROW) - inst.TRACE_ROW), float))
    rows = (np.abs(np.arange(inst.NROW) - inst.TRACE_ROW) <= 2) | (prof >= 0.1 * prof.max())
    sprof = scene.line_image(inp["ST"], inp["ST"].CD, np.arange(inst.NCOL), float(inst.TRACE_ROW), inst.NCOL / 2.0,
                             inp["T"]["module"] == "B",
                             1.2, shear=0.0).sum(1)
    return prof, rows, rows | (sprof >= SURFACE_PROTECT * sprof.max())


def draw(stamp, CD, cols, row0, xcen, spec, sg, sh):
    """A source's detection-band light as its line image on columns cols of a 2D whose cutout matrix is CD: the sum
    of its module copies in spec ((mirrored?, per-column module share or None), ...), width sg, shear sh."""
    out = None
    for mir, wv in spec:
        im = scene.line_image(stamp, CD, cols, row0, xcen, mir, sg, shear=sh)
        im = im if wv is None else im * wv[cols][None, :]
        out = im if out is None else out + im
    return out


def bases(stamp, CD, cols, row0, xcen, spec):
    """A source's line image drawn once per width and shear (the shifts are fitted in fit_shape)."""
    return [((sg, sh), b) for sg in WIDTHS for sh in SHEARS
            for b in [draw(stamp, CD, cols, row0, xcen, spec, sg, sh)] if np.any(b)]


def neighbour_copies(s, xcen, mirror, wA):
    """The copies of neighbour s's line that a feature at column xcen can be, in a 2D of module B only (mirror) or with
    per-column module-A share wA (None for one module): (spec, column offset e = feature column minus the neighbour's
    own column, row offset, label); with a trace model, e and the row offset of each copy at xcen."""
    k = int(np.clip(round(xcen), 0, inst.NCOL - 1))
    if s.copies is not None:
        allcols = np.arange(inst.NCOL)
        return [(((m == "B", None),), xcen - float(np.interp(xcen, allcols, cn)), float(np.interp(xcen, allcols, dr)),
                 "" if wA is None else f" [module-{m} copy]") for m, cn, dr, _ in s.copies
                if wA is None or (wA[k] > 0 if m == "A" else wA[k] < 1)]
    if wA is None:
        return [(((mirror, None),), (-1.0 if mirror else 1.0) * s.dx, s.dy, "")]
    return ([(((False, None),), float(s.dx), s.dy, " [module-A copy]")] if wA[k] > 0 else []) + \
           ([(((True, None),), -float(s.dx), s.dy, " [module-B copy]")] if wA[k] < 1 else [])


def fit_shape(bases_, R, w, use):
    """Best width, shear, row and column shift and non-negative amount of a line image (bases_ from bases) for the
    image R with weights w on the pixels use, all shifts of one base fitted at once: (chi2, amount, image, (width,
    shear, row shift, column shift))."""
    rsh = np.asarray(RSH, float)
    irs = np.floor(rsh).astype(int)
    frs = rsh - irs
    cs = np.asarray(COLSH, int)
    nr, nc = R.shape
    pr_, pc_ = int(max(abs(irs.min()), abs(irs.max() + 1))), int(np.abs(cs).max())
    wD, DD = w * R, float(np.sum(w * R * R))
    best = None
    for (sg, sh), base in bases_:
        P = np.pad(base, ((pr_, pr_), (pc_, pc_)))
        # the base shifted by a rows, at every column shift
        Sh = {a: np.stack([P[pr_ - a:pr_ - a + nr, pc_ - b:pc_ - b + nc] for b in cs])
              for a in range(int(irs.min()), int(irs.max()) + 2)}
        imgs = np.stack([(1.0 - f) * Sh[i] + f * Sh[i + 1] if f > 0 else Sh[i] for i, f in zip(irs, frs)]) * use
        num = np.einsum("abij,ij->ab", imgs, wD)
        den = np.einsum("abij,ij,abij->ab", imgs, w, imgs)
        amp = np.where(den > 0, np.maximum(0.0, num / np.where(den > 0, den, 1.0)), 0.0)
        c2 = DD - 2.0 * amp * num + amp ** 2 * den
        kk = np.unravel_index(int(np.argmin(c2)), c2.shape)
        if best is None or c2[kk] < best[0]:
            best = (float(c2[kk]), float(amp[kk]), imgs[kk], (sg, sh, RSH[kk[0]], float(COLSH[kk[1]])))
    return best


def clean_object(t, inp, L):
    """Steps 0-5 for target t with scene inp (scene.load) on the image L (its LINE2D); weights from WHT2D."""
    T, ST, wA = inp["T"], inp["ST"], inp["wA_col"]
    mags = config.OBJ.mag
    mirror = T["module"] == "B"                              # module-B exposures show sources mirrored left-right
    # the target's line image: its one module copy, or both copies at the same column weighted by module share
    T_SPEC = ((mirror, None),) if wA is None else ((False, wA), (True, 1.0 - wA))
    valid, w_all = T["valid"], weights(T)
    prof, trace_rows, prot_rows = target_rows(inp)
    # 0. streaks from bright stars
    streaks, streak_info = remove_streaks(t, T["module"], inp["sources"], L, w_all, prot_rows)
    L = L - streaks
    with fits.open(T["path"], memmap=False) as h:
        cont = np.where(valid, np.nan_to_num(np.asarray(h["SPEC2D"].data, float)
                                             - np.asarray(h["LINE2D"].data, float)), 0.0)
    cont_s, L_s = ndimage.uniform_filter(cont, 3), ndimage.uniform_filter(np.where(valid, L, 0.0), 3)
    S = L * np.sqrt(w_all)

    def line_image(stamp, row0, par, xcen, spec):
        """The fitted line image over the whole 2D (never truncated)."""
        image = draw(stamp, ST.CD, np.arange(inst.NCOL), row0, xcen, spec, par[0], par[1])
        return scene.shift_bilinear(image, par[2], par[3])

    # 1. features
    sm = ndimage.uniform_filter(np.where(valid, S, 0.0), 3)
    v = sm[valid]
    sig_sm = 1.4826 * float(np.median(np.abs(v - np.median(v))))
    lab, nlab = ndimage.label(sm > GROW_SIG * sig_sm)
    feats, model_sub, decision_map = [], np.zeros_like(L), np.zeros(L.shape, int)
    for k in range(1, nlab + 1):
        core = lab == k
        if core.sum() < MIN_PIX or sm[core].max() < SEED_SIG * sig_sm:
            continue
        fp = ndimage.binary_dilation(core, iterations=1) & valid
        rr, cc = np.nonzero(fp)
        pr, pc = np.unravel_index(np.argmax(np.where(core, sm, -np.inf)), sm.shape)
        cont_ratio = float(L_s[pr, pc] / abs(cont_s[pr, pc])) if cont_s[pr, pc] != 0 else np.inf
        touches = bool(fp[trace_rows].any())
        rec = {"id": t, "feature": len(feats) + 1, "col_lo": int(cc.min()), "col_hi": int(cc.max()),
               "row_lo": int(rr.min()), "row_hi": int(rr.max()), "peak_snr": float(sm[core].max()), "on_trace": touches,
               "cont_ratio": cont_ratio}
        ncols = int(cc.max() - cc.min() + 1)
        if cont_ratio < CONT_FRAC or ncols > MAX_LINE_COLS:
            decision_map[fp] = CODE["untouched"]
            feats.append(dict(rec, col_centre=float(pc), decision="untouched",
                              why=(f"continuum leftover: peak {cont_ratio:.0%} of the continuum underneath"
                                   if cont_ratio < CONT_FRAC else f"continuum structure: {ncols} columns long")))
            continue
        # 2. fit window, per-row background, fit pixels
        cols = np.arange(max(cc.min() - 8, 0), min(cc.max() + 8, inst.NCOL - 1) + 1)
        fpw = fp[:, cols]
        use = ndimage.binary_dilation(fpw, iterations=MARGIN) & valid[:, cols]
        Dw = L[:, cols].copy()
        bg = np.array([np.median(Dw[r, ~fpw[r] & valid[r, cols]]) if np.sum(~fpw[r] & valid[r, cols]) >= 5 else 0.0
                       for r in range(inst.NROW)])
        D, w = (Dw - bg[:, None]) * use, w_all[:, cols] * use
        chi_bg = float(np.sum(w * D * D))
        xc = float(np.sum(np.clip(S[:, cols] * fpw, 0, None) * cols[None, :])
                   / max(np.sum(np.clip(S[:, cols] * fpw, 0, None)), 1e-30))
        fitpix = w > 0

        def joint(imgs):
            """Non-negative joint fit of several line images: chi2, amounts."""
            Am = np.stack([im[fitpix] * np.sqrt(w[fitpix]) for im in imgs], 1)
            x, rn = nnls(Am, D[fitpix] * np.sqrt(w[fitpix]))
            return float(rn ** 2), x

        T_bases = bases(ST, ST.CD, cols, float(inst.TRACE_ROW), xc, T_SPEC)
        bT = fit_shape(T_bases, D, w, use)
        # each neighbour's best copy and shape; it counts only if most of its line image falls in the fit
        cands = []
        for s in inp["sources"]:
            pick = None
            for spec, e, dy, tag in neighbour_copies(s, xc, mirror, wA):
                if not (s.cov[0] - 3 <= xc - e <= s.cov[1] + 3):      # its spectrum must cover the feature
                    continue
                row0 = float(inst.TRACE_ROW + dy)
                bs = bases(s.stamp, ST.CD, cols, row0, xc, spec)
                b = fit_shape(bs, D, w, use) if bs else None
                if b is None or np.sum(np.clip(b[2], 0, None)) < IN_WINDOW_FRAC * np.sum(
                        np.clip(line_image(s.stamp, row0, b[3], xc, spec), 0, None)):
                    continue
                if pick is None or b[0] < pick["c2"]:
                    pick = dict(c2=b[0], img=b[2], par=b[3], bases=bs, stamp=s.stamp, row0=row0, spec=spec,
                                row=s.id, close=abs(dy) < CLOSE_DY,
                                label=f"{s.id}{tag} (dy {dy:+.1f}, {mags[s.id]:.1f} mag)")
            if pick is not None:
                cands.append(pick)
        cands.sort(key=lambda c: c["c2"])
        c2T = bT[0] if bT is not None else chi_bg
        gain = chi_bg - min([c2T] + [c["c2"] for c in cands[:1]])
        if gain < DCHI2:                              # no line image explains it: kept
            decision_map[fp] = CODE["unmodelled"]
            feats.append(dict(rec, col_centre=round(xc, 1), gain=gain, decision="unmodelled",
                              why="no line image explains it (kept)"))
            continue
        # main neighbour; the target's and the neighbours' images refitted in turn; up to two farther neighbours added
        T_img, sel = (bT[2] if bT is not None else np.zeros_like(D)), []
        if cands and chi_bg - cands[0]["c2"] >= DCHI2:
            sel = [dict(cands[0])]

            def resid(skip=None):
                imgs = [T_img] + [y["img"] for i, y in enumerate(sel) if i != skip]
                c2, x = joint(imgs)
                return D - sum(a * im for a, im in zip(x, imgs)), c2
            for _ in range(2):
                R, _ = resid()
                bt = fit_shape(T_bases, R + joint([T_img] + [y["img"] for y in sel])[1][0] * T_img, w, use)
                if bt is not None:
                    T_img = bt[2]
                for i, y in enumerate(sel):
                    by = fit_shape(y["bases"], resid(skip=i)[0], w, use)
                    if by is not None:
                        y["img"], y["par"] = by[2], by[3]
            for c in cands[1:]:
                if len(sel) >= 3:
                    break
                if c["close"]:                        # a neighbour on the target's trace is never an extra component
                    continue
                R, c2_now = resid()
                bz = fit_shape(c["bases"], R, w, use)
                if bz is not None and c2_now - joint([T_img] + [y["img"] for y in sel] + [bz[2]])[0] >= DCHI2:
                    sel.append(dict(c, img=bz[2], par=bz[3]))
        if sel:
            c2N, _ = joint([y["img"] for y in sel])
            c2TN, xTN = joint([T_img] + [y["img"] for y in sel])
        else:
            c2N, c2TN, xTN = chi_bg, c2T, np.zeros(1)
        dT, dN = c2N - c2TN, c2T - c2TN     # target needed on top of the neighbours; neighbours on top of the target
        names = " + ".join(y["label"] for y in sel) if sel else "none"
        # 3. decision
        subtract = []
        if not sel:
            dec, why = (("target", "only the target's line image explains it") if (touches and chi_bg - c2T >= DCHI2)
                        else ("unmodelled", "no bright neighbour's F356W line image explains it (kept)"))
        elif not touches:
            dec, why, subtract = "subtract", (f"off the target's trace: line image of {names} "
                                              f"(gain {chi_bg - c2N:.0f})"), sel
        elif dN >= DCHI2 and any(y["close"] for y in sel):
            close, far = [y for y in sel if y["close"]], [y for y in sel if not y["close"]]
            dec, why = "ambiguous", (f"a neighbour on the target's trace ({' + '.join(y['label'] for y in close)}) "
                                     "explains it (kept)")
            dF = joint([T_img] + [y["img"] for y in close])[0] - c2TN if far else 0.0
            if dF >= DCHI2:                           # farther neighbours needed on top: their part goes
                subtract = far
                why += f"; {' + '.join(y['label'] for y in far)} needed on top (by {dF:.0f}): their part subtracted"
        elif dN >= DCHI2 and dT < DCHI2:
            dec, why, subtract = "subtract", (f"line image of {names} needed (by {dN:.0f}), "
                                              f"the target's not (by {dT:.0f})"), sel
        elif dN >= DCHI2:
            dec, why, subtract = "blended", (f"both needed ({names} by {dN:.0f}, target by {dT:.0f}): "
                                             "neighbour part subtracted, target part kept"), sel
        elif dT >= DCHI2:
            dec, why = "target", f"the target's line image is needed (by {dT:.0f}), {names}'s is not (by {dN:.0f})"
        else:
            dec, why = "ambiguous", (f"the target's and {names}'s line images explain it equally "
                                     f"(by {dT:.0f} / {dN:.0f})")
        decision_map[fp] = CODE[dec]
        parts = []
        for y in subtract:                            # always the neighbours' part of the fit that includes the target
            amp = xTN[1 + next(i for i, z in enumerate(sel) if z is y)]
            model_sub += amp * line_image(y["stamp"], y["row0"], y["par"], xc, y["spec"])
            parts.append(f"{y['row']} x {amp:.3g} (width {y['par'][0]}, shear {y['par'][1]}, "
                         f"shifts {y['par'][2]:+.1f} row / {y['par'][3]:+.0f} col)")
        feats.append(dict(rec, col_centre=round(xc, 1), gain=gain, chi2_T=c2T, chi2_N=c2N, dT_target_needed=dT,
                          dN_neighbour_needed=dN, best_N=sel[0]["label"] if sel else "none", decision=dec, why=why,
                          subtracted_as="F356W line image of " + "; ".join(parts) if parts else ""))
    # 4. continuum bands
    L1 = L - model_sub
    _, CT = bands.neighbour_continuum_joint(cont, w_all, valid, prof, bands.source_basis(inp["sources"], mags))
    B = bands.inpaint_rows(cont - CT, valid)
    protect = ndimage.binary_dilation(np.isin(decision_map, (1, 2, 3, 4, 6)), iterations=2)
    tdom = (CT > np.abs(B)) & (CT * np.sqrt(w_all) > 1.0)          # pixels where the target's own continuum dominates
    band, diag = bands.band_model_simple(L1, w_all, valid, protect, B, tdom, trace_rows, sigma=BAND_SIGMA)
    info = {"id": t, "applied": True, "trend_sigma": BAND_SIGMA, "modelled_columns": diag["columns"],
            "own_fit_columns": diag["own_columns"], "rejected_columns": diag["rejected_columns"],
            "band_pixels_changed": int((np.abs(band * np.sqrt(w_all)) > 0.5).sum())}
    # 5. smooth surface, fitted off the target's protected rows; across them a straight line per column
    excl = (ndimage.binary_dilation(np.isin(decision_map, (1, 2, 3, 4, 5, 6)), iterations=2)
            | (prot_rows[:, None] & valid))
    S_, npar = bands.smooth_surface_2d(L1 - band, w_all, np.ones_like(valid), excl, kx=SURFACE[0], ky=SURFACE[1],
                                    lam=SURFACE[2])
    tr = np.flatnonzero(prot_rows)
    lo, hi = tr.min(), tr.max()
    ref = np.r_[max(lo - 3, 0):lo, hi + 1:min(hi + 4, inst.NROW)]
    gap = np.arange(lo, hi + 1)
    two_sided = bool((ref < lo).any() and (ref > hi).any())
    if prot_rows.all():                                       # the target fills the cutout: no surface
        S_[:] = 0.0
    elif two_sided:
        coef = np.linalg.lstsq(np.vstack([np.ones(ref.size), ref.astype(float)]).T, S_[ref, :], rcond=None)[0]
        S_[gap, :] = coef[0][None, :] + gap[:, None] * coef[1][None, :]
    else:                                                     # the target's rows reach the cutout edge: nothing on them
        S_[gap, :] = 0.0
    surf = np.where(valid, S_, 0.0)
    info.update({"surface": ",".join(f"{x:g}" for x in SURFACE), "surface_protect": SURFACE_PROTECT,
                 "protected_rows": f"{lo}-{hi}", "surface_params": npar,
                 "surface_target_rows": ("none: target fills the cutout" if prot_rows.all() else
                                         "line" if two_sided else "none: target reaches the cutout edge"),
                 "surface_rms_sn_off_trace": float(np.sqrt(np.mean(
                     (surf * np.sqrt(w_all))[~trace_rows][valid[~trace_rows]] ** 2))),
                 "surface_mean_sn_target_rows": float(np.mean((surf * np.sqrt(w_all))[gap][valid[gap]]))})
    return {"clean": L1 - band - surf, "model": model_sub, "band": band, "surface": surf, "band_info": info,
            "streaks": streaks, "streak_info": streak_info, "decision": decision_map, "feats": feats,
            "valid": valid, "w_all": w_all, "mod": T["module"], "wA_col": wA}



def run_one(job):
    """Clean one target and save its arrays; (features, band record, streak record) or (id, error)."""
    t, out, full = job
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN medians of empty rows and windows
            inp = load(t)
            res = clean_object(t, inp, np.nan_to_num(inp["T"]["L"]))
    except (OSError, ValueError, KeyError, IndexError, np.linalg.LinAlgError) as exc:   # recorded, the run goes on
        return None, {"id": t, "error": f"{type(exc).__name__}: {exc}"[:300]}
    keep = ("clean", "model", "band", "surface", "streaks") if full else ("clean", "model", "streaks")
    np.savez_compressed(out / f"{t}_clean.npz", decision=res["decision"].astype(np.int8),
                        **{k: res[k].astype(np.float32) for k in keep})
    return (res["feats"], res["band_info"], res["streak_info"]), None


def clean(cfg_path, ids, output_dir, workers=1, full=False):
    """Clean the targets ids into output_dir (objects/<id>_clean.npz and the tables); returns the features."""
    (output_dir / "objects").mkdir(parents=True)
    jobs = [(int(t), output_dir / "objects", full) for t in ids]
    with Pool(workers, initializer=config.setup, initargs=(cfg_path,)) as pool:
        results = pool.map(run_one, jobs, chunksize=1)
    feats = [f for r, _ in results if r for f in r[0]]
    tables = {"features": feats, "bands": [r[1] for r, _ in results if r], "streaks": [r[2] for r, _ in results if r]}
    for name, rows in tables.items():
        pd.DataFrame(rows).to_parquet(output_dir / f"{name}.parquet", index=False)
    pd.DataFrame([e for _, e in results if e], columns=["id", "error"]).to_csv(output_dir / "errors.csv", index=False)
    return pd.DataFrame(feats)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--ids", type=Path, help="CSV with column id: only these targets (default: every target)")
    ap.add_argument("--full", action="store_true", help="also save the band model and the surface")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.output_dir.exists():
        print(f"refusing to overwrite {a.output_dir}", file=sys.stderr)
        return 1
    memory.guard(config.load(a.config)["run"]["max_memory_gb"])
    cfg, obj = config.setup(a.config)
    ids = pd.read_csv(a.ids).id.tolist() if a.ids else obj.index[obj.target & (obj.spectrum_2d != "")].tolist()
    feats = clean(cfg["path"], ids, a.output_dir, a.workers, a.full)
    print(f"{len(ids)} targets cleaned, {len(feats)} features")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
