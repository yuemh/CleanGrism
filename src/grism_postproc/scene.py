"""The scene around a target: its 2D product, its own detection-band stamp and its neighbours.

1. 2D product (read_product): LINE2D, WHT2D and their valid pixels; the five trace rows summed into a 1D continuum
   (SPEC2D - LINE2D) with its inverse variance; the columns that hold data on at least three trace rows (coverage);
   the share of module-A exposures.
2. Stamp: the object's detection-band light, background subtracted (median of the cutout border), inside its own part
   of its smoothed > 2 sigma segment, box-smoothed to the grism pixel scale, unit sum. The segment is split by a
   watershed of the smoothed image with markers at every catalogued source of the field within MARKER_RADIUS;
   markers closer than SAME_PX cutout pixels are the object itself, and sources outside the cutout get markers at the
   segment edge pixels closer to them than to the object. An object undetected in its own cutout gets a Gaussian of
   FALLBACK_SIGMA cutout pixels. render() draws the stamp on any grid of 2D pixels around a centre (module-B
   exposures mirror the dispersion axis); line_image() places it at a row and column of the 2D, broadened by a line
   width and sheared by a velocity gradient.
3. Neighbours: catalogued objects of the field within NEIGHBOUR_BOX whose light can reach the target's 2D (at most
   DY_MAX rows across the dispersion and MAX_DX columns along it). For a target observed in one module, their
   position in its 2D comes from the two products' exposure tables (STATS: mean detector offset over the shared
   exposures, times the module's dispersion scale K_DISP_MODULE); otherwise from the catalogue positions and the
   target's cutout WCS. With a trace model (load's copies: traces.copies), each neighbour is instead placed along the
   curved traces: per module copy, its own column and its row offset at every column of the target's 2D; it is kept
   where its spectrum covers its own column and the row offset is at most DY_MAX (objects within DY_MAX + TRACE_MARGIN
   rows by catalogue offset are tried). Each neighbour keeps its stamp, its row profile (the stamp summed along the
   dispersion), the columns of the target's 2D its spectrum covers and its continuum S/N.
The geometry and stamps are those of the deblending code the cleaning was developed with (deblend_core, stamps,
continuum_residual and scene_model of explore/ownership/deblend_runs/v4scratch_r8e_dev_v1/code); only the parts the
cleaning uses are kept, with the same arithmetic.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from scipy import ndimage
from skimage.segmentation import watershed

from . import config
from .instrument import CUT_PER_GRISM, DWAVE, EXT, IMAGE_HDU, K_DISP, NCOL, NROW, TRACE_ROW, TRACE_ROWS, WAVE0

NEIGHBOUR_BOX = 0.02          # deg: neighbours searched within this offset in RA and Dec
DY_MAX = 17.0                 # rows: farthest neighbour across the dispersion
STATS_MARGIN = 4.0            # rows: neighbours searched this much farther when exposure tables give the geometry
TRACE_MARGIN = 10.0           # rows: and when traces do (catalogue rows differ from trace rows by up to 7 rows)
MAX_DX = 905.0                # columns: farthest neighbour along the dispersion (beyond, it misses the 2D)
K_DISP_MODULE = {"A": 0.9764, "B": 0.9789}   # 2D columns per detector pixel of offset, per module
MARKER_RADIUS = 3.0 / 3600    # deg: catalogued sources within this offset split the stamp's segment
SAME_PX = 4.0                 # cutout pixels: markers this close to the object are the object itself
FALLBACK_SIGMA = 1.7          # cutout pixels: Gaussian of an object undetected in its own cutout
ROWS = np.arange(NROW, dtype=float)
COLS = np.arange(NCOL, dtype=float)


def read_product(path):
    """2D product: LINE2D, WHT2D, valid pixels, 1D continuum and inverse variance of the trace rows, covered columns
    (first, last; -1 without data) and module-A share."""
    with fits.open(path, memmap=False) as h:
        L = h[EXT["line"]].data.astype(np.float64)
        W = h[EXT["weight"]].data.astype(np.float64)
        S = h[EXT["spec"]].data.astype(np.float64)
        mods = np.array([str(m).strip() for m in h[EXT["stats"]].data["module"]])
    valid = np.isfinite(L) & np.isfinite(W) & (W > 0) & np.isfinite(S)
    r = TRACE_ROWS
    cont1d = np.where(valid[r], S[r] - L[r], 0.0).sum(0)
    var = np.where(valid[r], 1.0 / np.where(valid[r], W[r], 1.0), 0.0).sum(0)
    ok = (valid[r].sum(0) >= 3) & (var > 0)
    w = np.where(ok, 1.0 / np.where(ok, var, 1.0), 0.0)
    cols = np.flatnonzero(ok)
    cov = (cols.min(), cols.max()) if cols.size else (-1, -1)
    wA = float((mods == "A").mean()) if mods.size else 0.5
    return dict(cont=cont1d.astype(np.float32), w=w.astype(np.float32), cov=cov, wA=wA, L=L, W=W, valid=valid)


def read_stats(path):
    """Exposure names, modules and the source's detector position (x0, y0) in each exposure (STATS)."""
    with fits.open(path, memmap=False) as h:
        st = h[EXT["stats"]].data
        return {"name": np.array([str(n).strip() for n in st["name"]]),
                "module": np.array([str(m).strip() for m in st["module"]]),
                "x0": np.asarray(st["x0"], float), "y0": np.asarray(st["y0"], float)}


def product_module(stats):
    """A, B or mixed: the modules of a product's exposures."""
    mods = sorted(set(stats["module"].tolist()))
    return mods[0] if len(mods) == 1 else "mixed"


def stats_offset(st_t, st_n):
    """Mean detector offset (dX0, dY0) of a neighbour from the target over their shared exposures, or None."""
    common, it, in_ = np.intersect1d(st_t["name"], st_n["name"], return_indices=True)
    if common.size == 0:
        return None
    dX = st_n["x0"][in_] - st_t["x0"][it]
    dY = st_n["y0"][in_] - st_t["y0"][it]
    return float(dX.mean()), float(dY.mean())


def module_a_share(path):
    """Per column, the share of module-A exposures among the product's exposures covering it (STATS wave_0, wave_1)."""
    with fits.open(path, memmap=False) as h:
        st = h[EXT["stats"]].data
        isA = np.array([str(m).strip() == "A" for m in st["module"]])
        w0, w1 = np.asarray(st["wave_0"], float), np.asarray(st["wave_1"], float)
    lam = WAVE0 + DWAVE * np.arange(NCOL)
    cov = (lam[None, :] >= w0[:, None] - 1e-6) & (lam[None, :] <= w1[:, None] + 1e-6)
    n = cov.sum(0)
    return np.where(n > 0, cov[isA].sum(0) / np.maximum(n, 1), isA.mean())


class Stamp:
    """Own-segment detection-band light of one object (step 2), unit sum, with its cutout WCS (CD, x0, y0)."""

    def __init__(self, path, ra, dec, others_ra=(), others_dec=(), same_px=SAME_PX):
        with fits.open(path, memmap=False) as h:
            img = h[IMAGE_HDU].data.astype(np.float64)
            hdr = h[IMAGE_HDU].header
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)        # header fixes reported by astropy
            w = WCS(hdr)
        self.CD = w.pixel_scale_matrix
        x0, y0 = w.world_to_pixel_values(ra, dec)
        self.x0, self.y0 = float(x0), float(y0)
        img = np.where(np.isfinite(img), img, 0.0)
        border = np.concatenate([img[:8].ravel(), img[-8:].ravel(), img[:, :8].ravel(), img[:, -8:].ravel()])
        bg = np.median(border)
        sm = ndimage.gaussian_filter(img - bg, 1.0)
        bsm = np.concatenate([sm[:8].ravel(), sm[-8:].ravel(), sm[:, :8].ravel(), sm[:, -8:].ravel()])
        noise = 1.4826 * np.median(np.abs(bsm - np.median(bsm))) + 1e-12
        lab, n = ndimage.label(sm > 2.0 * noise)
        iy, ix = int(round(np.clip(self.y0, 0, img.shape[0] - 1))), int(round(np.clip(self.x0, 0, img.shape[1] - 1)))
        seg = 0
        if n:
            seg = lab[iy, ix]
            if seg == 0:
                yy, xx = np.nonzero(lab)
                d = np.hypot(yy - self.y0, xx - self.x0)
                if d.min() <= 3.0:
                    seg = lab[yy[np.argmin(d)], xx[np.argmin(d)]]
        if seg:
            own = lab == seg
            mask = ndimage.binary_dilation(own, iterations=2)
            if len(others_ra):
                ox, oy = w.world_to_pixel_values(np.asarray(others_ra, float), np.asarray(others_dec, float))
                ox, oy = np.atleast_1d(ox), np.atleast_1d(oy)
                far = np.hypot(ox - self.x0, oy - self.y0) >= same_px
                ox, oy = ox[far], oy[far]
                inside = (ox >= 0) & (ox <= img.shape[1] - 1) & (oy >= 0) & (oy <= img.shape[0] - 1)
                oi = np.clip(np.rint(oy).astype(int), 0, img.shape[0] - 1)
                oj = np.clip(np.rint(ox).astype(int), 0, img.shape[1] - 1)
                ins = inside & own[oi, oj]
                markers = np.zeros(img.shape, np.int32)
                for k in np.flatnonzero(ins):
                    if markers[oi[k], oj[k]] == 0:
                        markers[oi[k], oj[k]] = k + 2
                edge = np.zeros(img.shape, bool)                  # sources outside the cutout: their edge pixels
                edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
                ey, ex = np.nonzero(edge & own)
                outk = np.flatnonzero(~inside)
                if ey.size and outk.size:
                    d_obj = np.hypot(ex - self.x0, ey - self.y0)
                    d_out = np.hypot(ex[:, None] - ox[outk][None], ey[:, None] - oy[outk][None])
                    for p_ in np.flatnonzero(d_out.min(1) < d_obj):
                        markers[ey[p_], ex[p_]] = outk[np.argmin(d_out[p_])] + 2
                if markers.any():
                    ty, tx = (iy, ix) if own[iy, ix] else np.unravel_index(np.argmax(np.where(own, sm, -np.inf)),
                                                                           img.shape)
                    markers[ty, tx] = 1
                    basins = watershed(-sm, markers, mask=own)
                    others = own & ~(basins == 1)
                    mask = ndimage.binary_dilation(basins == 1, iterations=2) & ~others
            t = np.clip(img - bg, 0, None) * mask
        else:
            yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
            t = np.exp(-0.5 * ((xx - self.x0) ** 2 + (yy - self.y0) ** 2) / FALLBACK_SIGMA ** 2)
        t = ndimage.uniform_filter(t, size=2)
        self.img = t / max(t.sum(), 1e-30)
        yy, xx = np.nonzero(self.img > 0)                            # radius (2D pixels) holding 99.5% of the light
        if yy.size == 0:
            self.extent = 3.0
        else:
            wv = self.img[yy, xx]
            r = np.hypot(xx - self.x0, yy - self.y0) / CUT_PER_GRISM
            o = np.argsort(r)
            c = np.cumsum(wv[o]) / wv.sum()
            self.extent = float(r[o][min(int(np.searchsorted(c, 0.995)), len(o) - 1)])

    def render(self, CDt, rr, cc, r0, c0, mirror):
        """The stamp on the 2D pixels (rows rr, columns cc) of a target with cutout matrix CDt, centred at (r0, c0);
        mirrored along the dispersion for module B."""
        dcol = (cc - c0) * (-1.0 if mirror else 1.0)
        sky = CDt @ np.vstack([(dcol * CUT_PER_GRISM).ravel(), ((rr - r0) * CUT_PER_GRISM).ravel()])
        npx = np.linalg.solve(self.CD, sky)
        v = ndimage.map_coordinates(self.img, [self.y0 + npx[1], self.x0 + npx[0]], order=1, cval=0.0)
        return v.reshape(rr.shape) * CUT_PER_GRISM ** 2


def profile_funcs(stamp, CD):
    """Cross-dispersion profile of a stamp (per grism row) and its first two derivatives, as functions of the row."""
    off = np.arange(-12.0, 12.01, 0.25)
    cc = np.arange(-30.0, 31.0)
    rr, c2 = np.meshgrid(off, cc, indexing="ij")
    p = stamp.render(CD, rr, c2, 0.0, 0.0, False).sum(1)
    p = p / max(np.trapezoid(p, off), 1e-30)
    d1 = np.gradient(p, off)
    d2 = np.gradient(d1, off)

    def at(arr):
        """The profile arr as a function of the row offset (zero outside)."""
        return lambda x: np.interp(x, off, arr, left=0.0, right=0.0)
    return at(p), at(d1), at(d2)


def line_image(stamp, CDt, cols, r0, c0, mirror, sig, shear=0.0):
    """A stamp drawn as an emission line on the 2D (all rows, columns cols) at (r0, c0): mirrored for module B,
    broadened by sig columns (Gaussian sigma), sheared by shear columns per row (velocity gradients). The drawn block
    covers the stamp's 99.5% light radius."""
    out = np.zeros((NROW, len(cols)))
    if len(cols) == 0 or not np.isfinite(c0):
        return out
    ext = stamp.extent
    half = int(np.clip(np.ceil(ext + 4.0 * sig + 2.0 + abs(shear) * min(ext, 16.0)), 10, 90))
    pad = int(np.ceil(4.0 * sig)) + 1
    lo, hi = max(int(cols.min()) - pad, int(np.floor(c0)) - half), min(int(cols.max()) + pad, int(np.ceil(c0)) + half)
    if hi < lo:
        return out
    blk = np.arange(lo, hi + 1)
    rr, cc = np.meshgrid(ROWS, blk.astype(float), indexing="ij")
    t = stamp.render(CDt, rr, cc - shear * (rr - r0), r0, c0, mirror)
    if sig > 0.3:
        t = ndimage.gaussian_filter1d(t, sig, axis=1, mode="constant")
    pos = np.searchsorted(blk, cols)
    ok = (cols >= blk[0]) & (cols <= blk[-1])
    out[:, ok] = t[:, pos[ok]]
    return out


def shift_bilinear(X, sr, sc):
    """X shifted by (sr, sc) pixels (output[i] = X[i - shift], bilinear, zero outside)."""
    ir, ic = int(np.floor(sr)), int(np.floor(sc))
    fr, fc = sr - ir, sc - ic
    out = np.zeros_like(X, dtype=float)
    nr, nc = X.shape
    for dr_, wr in ((0, 1.0 - fr), (1, fr)):
        for dc_, wc in ((0, 1.0 - fc), (1, fc)):
            wgt = wr * wc
            if wgt <= 0:
                continue
            a, b = ir + dr_, ic + dc_
            r0, r1, c0, c1 = max(a, 0), min(nr + a, nr), max(b, 0), min(nc + b, nc)
            if r1 <= r0 or c1 <= c0:
                continue
            out[r0:r1, c0:c1] += wgt * X[r0 - a:r1 - a, c0 - b:c1 - b]
    return out


def pixel_scale(L, W, valid):
    """Robust scatter of the off-trace pixel S/N (|S/N| < 4), clipped to 0.5-3: WHT2D's noise scale for this 2D."""
    S = np.where(valid, np.nan_to_num(L) * np.sqrt(np.where(valid, W, 0.0)), np.nan)
    S[np.abs(np.arange(NROW) - TRACE_ROW) <= 3] = np.nan
    v = S[np.isfinite(S) & (np.abs(S) < 4)]
    if v.size < 1000:
        return 1.0
    return float(np.clip(1.4826 * np.median(np.abs(v - np.median(v))), 0.5, 3.0))


def geometry(t):
    """(cutout pixel-scale matrix CD, has module-A exposures, has module-B exposures) of object t."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)            # header fixes reported by astropy
        CD = WCS(fits.getheader(config.OBJ.at[t, "image"], IMAGE_HDU)).pixel_scale_matrix
    mods = set(read_stats(config.OBJ.at[t, "spectrum_2d"])["module"].tolist())
    return CD, "A" in mods, "B" in mods


def neighbours(t, CD, max_dy):
    """(id, dx, dy) of the field's objects near target t: dx columns and dy rows in its 2D from the catalogue
    positions and its cutout matrix CD, |dy| <= max_dy, |dx| < MAX_DX."""
    o = config.OBJ
    f = o[o.field == o.at[t, "field"]]
    cosd = np.cos(np.radians(o.at[t, "dec"]))
    xi, eta = (f.ra.to_numpy() - o.at[t, "ra"]) * cosd, f.dec.to_numpy() - o.at[t, "dec"]
    near = (np.abs(xi) < NEIGHBOUR_BOX) & (np.abs(eta) < NEIGHBOUR_BOX) & (f.index.to_numpy() != t)
    dp = np.linalg.solve(CD, np.vstack([xi[near], eta[near]]))
    dy, dx = dp[1] / CUT_PER_GRISM, K_DISP * dp[0] / CUT_PER_GRISM
    k = (np.abs(dy) <= max_dy) & (np.abs(dx) < MAX_DX)
    return list(zip(f.index.to_numpy()[near][k], dx[k], dy[k]))


def make_stamp(t, field):
    """Stamp of object t, the other catalogued objects of its field (rows of the object table) as markers."""
    ra, dec = config.OBJ.at[t, "ra"], config.OBJ.at[t, "dec"]
    cosd = np.cos(np.radians(dec))
    near = ((np.abs((field.ra.to_numpy() - ra) * cosd) < MARKER_RADIUS)
            & (np.abs(field.dec.to_numpy() - dec) < MARKER_RADIUS) & (field.index.to_numpy() != t))
    return Stamp(config.OBJ.at[t, "image"], ra, dec, field.ra.to_numpy()[near], field.dec.to_numpy()[near])


def spans(lo, hi, dx, wA):
    """Column spans (first, last, sign, module weight) a neighbour's spectrum covering lo..hi of its own 2D occupies in
    the target's 2D: the module-A copy at +dx and the module-B copy at -dx, each when its module holds > 5%."""
    out = []
    if wA > 0.05:
        out.append((lo + dx, hi + dx, 1.0, wA))
    if wA < 0.95:
        out.append((lo - dx, hi - dx, -1.0, 1.0 - wA))
    return out


@dataclass
class Source:
    """A neighbour in the target's 2D: offsets (dx columns, dy rows; NaN with a trace model), row profile functions,
    covered target columns, coverage of its own 2D, continuum S/N, stamp and, with a trace model, its copies
    [(module, own column, row offset, covered)], each an array over the target's columns."""
    id: int
    dx: float
    dy: float
    prof: tuple
    cols: np.ndarray
    cov: tuple
    cont_snr: float
    stamp: Stamp
    copies: list = None

    def row_offsets(self):
        """[(row offset at each target column, covered target columns)]: one per copy, or dy everywhere."""
        if self.copies is None:
            return [(np.full(NCOL, self.dy), self.cols)]
        return [(dr, cov) for _, _, dr, cov in self.copies]


def load(t, keep=None, copies=None):
    """Scene of target t (step 1-3): its product T (with path and module), stamp ST, row profile functions tgp and
    neighbours (Source list; with keep, only the ids for which keep(id) is true). copies: None for constant offsets,
    or traces.copies to place the neighbours along curved traces."""
    tpath = config.OBJ.at[t, "spectrum_2d"]
    T = read_product(tpath)
    T["path"] = tpath
    st_t = read_stats(tpath)
    T["module"] = product_module(st_t)
    field = config.OBJ[config.OBJ.field == config.OBJ.at[t, "field"]]
    ST = make_stamp(t, field)
    tgp = profile_funcs(ST, ST.CD)
    use_stats = copies is None and T["module"] in ("A", "B")
    share = {"A": T["wA"], "B": 1.0 - T["wA"]}
    srcs = []
    for nr, dx, dy in neighbours(t, ST.CD, DY_MAX + (TRACE_MARGIN if copies else STATS_MARGIN if use_stats else 0.0)):
        if keep is not None and not keep(nr):
            continue
        npath = config.OBJ.at[nr, "spectrum_2d"]
        if not npath:
            continue
        try:
            cp = None
            if copies:                               # module copies that come within DY_MAX rows somewhere
                cp = [(m, cn, dr) for m, cn, dr in copies(t, nr, COLS)
                      if share[m] > 0.05 and (np.abs(dr) <= DY_MAX).any()]
                if not cp:
                    continue
            N = read_product(npath)
            st_n = read_stats(npath) if use_stats else None
            SO = make_stamp(nr, field)
        except (OSError, KeyError, ValueError, IndexError) as exc:   # an unreadable neighbour is left out
            print(f"{t}: neighbour {nr} left out ({type(exc).__name__}: {exc})", flush=True)
            continue
        lo, hi = N["cov"]
        cols = np.zeros(NCOL, bool)
        if cp is not None:                           # each copy covers the columns where its own column is covered
            cp = [(m, cn, dr, (cn >= lo) & (cn <= hi) & (np.abs(dr) <= DY_MAX)) for m, cn, dr in cp]
            cp = [c for c in cp if c[3].any()]
            for c in cp:
                cols |= c[3]
            dx = dy = np.nan
        else:
            if use_stats:
                off = stats_offset(st_t, st_n)
                if off is not None:
                    dx, dy = K_DISP_MODULE[T["module"]] * off[0], off[1]
            if abs(dy) > DY_MAX or abs(dx) >= MAX_DX:
                continue
            for a, b, _, _ in spans(lo, hi, dx, T["wA"]):
                a_, b_ = max(int(np.ceil(a)), 0), min(int(np.floor(b)), NCOL - 1)
                if b_ >= a_:
                    cols[a_:b_ + 1] = True
        if lo < 0 or not cols.any():
            continue
        csn = (N["cont"] * np.sqrt(N["w"]))[N["w"] > 0]
        srcs.append(Source(int(nr), float(dx), float(dy), profile_funcs(SO, ST.CD), cols, (lo, hi),
                           float(np.median(csn)) if csn.size else 0.0, SO, cp))
    return {"id": int(t), "T": T, "ST": ST, "tgp": tgp, "sources": srcs}
