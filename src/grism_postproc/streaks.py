"""Step 0 of clean.py: streaks from bright stars, detected and removed before the rest of the cleaning.

Why the streaks are straight lines through one point, evenly spaced. A star's diffraction pattern (spikes, rings,
speckles) grows in proportion to wavelength. Seen in another object's 2D spectrum, each feature of the pattern moves
across the rows linearly with column, and every such line passes through the point where the star's wavelength would
be zero: column c0 = dX - WAVE0 / DWAVE (module A; -dX for module B, whose spectra are mirrored) and row r0 = 15 + dY,
where (dX, dY) is the star's offset from the object in grism pixels along and across the dispersion. These lines form
a "fan". The pattern of the mirror's hexagonal segments repeats every wavelength / PITCH, so neighbouring streaks are a
predicted number of rows apart (7-12 rows here).

1. Stars: catalogue sources brighter than STAR_MAG in the object's field, at most MAX_DY rows away across the
   dispersion and MAX_DX columns along it (farther along it, the star's dispersed light cannot reach the 2D, and the
   test sets never went beyond); one fan per star and per grism module the object was observed in. No fan: nothing is
   done.
2. Detection, per fan. S/N image of the 2D without the left-out rows (the span of the target's protected rows, from
   clean.target_rows, and the rows within NEIGHBOUR_ROWS of a neighbour whose continuum S/N exceeds
   NEIGHBOUR_SNR, at the columns it covers, whose residual spectrum would otherwise be taken for streaks) and invalid
   pixels. Each row is divided
   by the robust scatter of its pixels (the weights' noise is not exact in every row); compact pixels
   (|S/N| > DETECT_CLIP) are left out and a running median of ROW_FILTER columns is subtracted along each row
   (row-to-row levels would look like nearly horizontal lines). Fan coordinate of a pixel:
   u = r0 + (row - r0) (CENTRE - c0) / (column - c0), the row its line has at column CENTRE. The S/N is summed along
   each one-row line and divided by sqrt(pixels) (lines with fewer than MIN_PIXELS pixels dropped) and a cubic in u is
   removed: the fan's profile. Its periodogram power, summed over spacings from 2 rows to (1 + WINDOW) times the
   predicted spacing (the star's wavelength at column CENTRE / PITCH, in rows), is compared with the same sum along
   null fans: fans of the same image pointing at no star, mirrored across the trace with apex distance within
   NULL_RANGE of the star's (structure along the rows projects onto them as onto the star's fan), and far enough from
   every bright star's apex to smear its streaks over NULL_SMEAR spacings. Neighbouring pixels and lines are
   correlated and the noise differs between objects, so each object's null fans set its own noise level. The ratio
   of the two is turned into a false-alarm probability (Gamma distribution with one degree of freedom per independent
   frequency of the band) and the score is -log10 of it. Streaks are detected when the score exceeds THRESHOLD, just
   above the largest score of 168 control objects (no source brighter than 17 mag within 600 rows), each tested with
   the fans of 48 pretend stars (detection_test_v6 of the original project).
3. Model of each detected fan: every line (one row of u apart) has its own brightness along the columns (cubic
   B-splines, knots every KNOT columns); a pixel between two lines takes their linear mix. Two penalties, each with
   strength relative to the data's information: first differences along each line (PENALTY), and a periodic tie
   (TIE) that pulls each line toward the line one period P further, P being the searched spacing of largest
   periodogram power around the predicted spacing and its half (doubled if it is below HALF of the predicted spacing,
   so both spacing families are covered). All fans are fitted jointly to the 2D with its weights, without the
   left-out rows, by least squares with one CLIP-sigma clipping pass.
4. The model is subtracted everywhere. Where a line has data, the data decide its brightness. Inside the left-out
   rows, where it has none, it follows the lines one period away, which do have data.
Copied from explore/ownership/simple/star_streaks.py of the original project (same arithmetic); the stars are the
object table's entries brighter than STAR_MAG, with their mosaic positions.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve
from scipy.special import gammaincc

from . import config
from .bands import bspline_basis
from . import instrument as inst

STAR_MAG = 16.0                      # stars that may leave streaks (detection-band AB magnitude); removed if detected
MAX_DY = 300.0                       # farthest star across the dispersion (rows)
MAX_DX = 1500.0                      # farthest star along the dispersion (columns); beyond, no light reaches the 2D
DETECT_CLIP = 5.0                    # detection: compact bright pixels left out (S/N)
ROW_FILTER = 151                     # detection: running median along rows (columns)
MIN_PIXELS = 30                      # detection: shortest line used (pixels)
MIN_LINES = 40                       # detection: fewest lines in a profile (two cycles of a 20-row spacing)
PITCH = 1.32                         # mirror segment pitch (m)
WINDOW = 0.15                        # spacings searched around the predicted spacing and its half (fraction)
STEPS = 25                           # spacings tried in each window (the model's period)
THRESHOLD = 8.8                      # detection: above the largest of 5,928 control scores (8.76, detection_test_v6)
NULL_RANGE = 1.25                    # null fans: mirrored apex, trace distance within this factor of the star's
NULL_SMEAR = 2.0                     # null fans smear every star's streaks over at least this many spacings
NULL_MIN = 5                         # fewest testable null fans for a score
BAND_STEPS = 100                     # frequencies of the detection band
NEIGHBOUR_SNR = 100.0                # neighbours brighter than this continuum S/N have their rows left out
NEIGHBOUR_ROWS = 2                   # rows left out on each side of such a neighbour's trace
HALF = 0.7                           # detected spacing below this fraction of the predicted one: half-spacing family
KNOT = 50                            # columns between spline knots along a line
PENALTY = 1.0                        # first-difference penalty along lines, relative to the data's information
CLIP = 5.0                           # clipping pass of the fit (sigma)
TIE = 0.3                            # periodic tie between lines one period apart, relative to the data's information
CENTRE = 450.0                       # the fan coordinate is the row a line has at this column


def stars(t):
    """Object t's row of the object table and the stars of its field (entries brighter than STAR_MAG)."""
    o = config.OBJ
    me = o.loc[t]
    return me, o[(o.field == me.field) & (o.mag <= STAR_MAG)]


def star_fans(dx, dy, module):
    """(c0, r0) of the fans of a star at (dx, dy) grism pixels from an object observed in module A, B or both."""
    return [((dx if m == "A" else -dx) - inst.WAVE0 / inst.DWAVE, inst.TRACE_ROW + dy)
            for m in {"mixed": "AB"}.get(module, module)]


def fan_points(t, module):
    """(c0, r0) of every fan of object t: one per bright star within MAX_DY rows and MAX_DX columns and per module
    observed."""
    (me, field_stars), out = stars(t), []
    for s, st in field_stars.iterrows():
        dx, dy = (st.x - me.x) / inst.CUT_PER_GRISM, (st.y - me.y) / inst.CUT_PER_GRISM
        if s != t and abs(dy) <= MAX_DY and abs(dx) <= MAX_DX:
            out += star_fans(dx, dy, module)
    return out


def star_rows(t):
    """Apex rows (15 + dY) of every catalogue star in object t's field."""
    me, field_stars = stars(t)
    near = field_stars[field_stars.index != t]
    return list(inst.TRACE_ROW + (near.y - me.y) / inst.CUT_PER_GRISM)


def left_out_rows(sources, protected):
    """Rows the test and the fit leave out: the span of the target's protected rows and the rows of bright neighbours
    (sources of scene.load)."""
    lo, hi = np.flatnonzero(protected)[[0, -1]]
    rows = (np.arange(inst.NROW) >= lo) & (np.arange(inst.NROW) <= hi)
    for s in sources:
        if float(s.cont_snr) > NEIGHBOUR_SNR:
            for dy, cov in s.row_offsets():          # its rows at the columns it covers (one row without a trace model)
                near = np.abs(np.arange(inst.NROW)[:, None] - (inst.TRACE_ROW + dy[cov])[None, :]).min(1)
                rows |= near <= NEIGHBOUR_ROWS
    return rows


def snr_image(img, w, rows):
    """S/N image of img prepared for detection (step 2) without the left-out rows, and the pixels used."""
    z = np.where(w > 0, img * np.sqrt(w), 0.0)
    use = (w > 0) & ~rows[:, None]
    scatter = [1.4826 * np.median(np.abs(r[u])) if u.sum() >= MIN_PIXELS else 1.0 for r, u in zip(z, use)]
    z = z / np.maximum(np.array(scatter), 1e-6)[:, None]
    keep = use & (np.abs(z) < DETECT_CLIP)
    z = z - ndimage.generic_filter(np.where(keep, z, np.nan), np.nanmedian, size=(1, ROW_FILTER), mode="nearest")
    return z, keep & np.isfinite(z)


def line_profile(z, keep, u):
    """Profile across lines u: S/N summed along each one-row line bin / sqrt(pixels), a cubic removed; None if short."""
    if keep.sum() < MIN_PIXELS:
        return None, None
    b = np.round(u[keep]).astype(int)
    n = np.bincount(b - b.min())
    s = np.bincount(b - b.min(), weights=z[keep])
    ok = n >= MIN_PIXELS
    x, y = np.flatnonzero(ok) + b.min(), s[ok] / np.sqrt(n[ok])
    if len(x) < MIN_LINES:
        return None, None
    return x, y - np.polyval(np.polyfit(x, y, 3), x)


def periodogram(x, y, periods):
    """Periodogram power |sum y exp(-2 pi i x / P)|^2 / N of the profile y(x) at each spacing P of `periods` (rows)."""
    f = 1 / np.asarray(periods)
    return np.abs(np.exp(-2j * np.pi * f[:, None] * x[None, :]) @ y) ** 2 / len(x)


def power(x, y, periods):
    """Largest periodogram power over the spacings `periods` (rows) and the spacing where it is reached."""
    p = periodogram(x, y, periods)
    k = int(np.argmax(p))
    return float(p[k]), float(periods[k])


def predicted_spacing(c0):
    """Wavelength / PITCH in rows, the wavelength being the star's at column CENTRE."""
    return inst.DWAVE * (CENTRE - c0) * 1e-6 / PITCH * 206264.8 / inst.GRISM_PIX


def searched_spacings(c0):
    """The spacings tried for the fan with column c0: within WINDOW of the predicted spacing and of its half."""
    p = predicted_spacing(c0)
    around = np.linspace((1 - WINDOW) * p, (1 + WINDOW) * p, STEPS)
    return np.r_[around, around / 2]


def fan_coordinate(shape, c0, r0):
    """Fan coordinate u of every pixel (the row its line has at column CENTRE)."""
    rows, cols = np.indices(shape)
    return r0 + (rows - r0) * (CENTRE - c0) / (cols - c0)


def fan_power(z, keep, c0, r0):
    """Largest periodogram power of the fan through (c0, r0) over the searched spacings, the spacing where it is
    reached and the predicted spacing; None if too few lines."""
    x, y = line_profile(z, keep, fan_coordinate(z.shape, c0, r0))
    if y is None:
        return None
    return (*power(x, y, searched_spacings(c0)), predicted_spacing(c0))


def null_rows(c0, r0, stars, cols):
    """Apex rows of the null fans of fan (c0, r0): mirrored across the trace with apex distance within NULL_RANGE of
    the star's, and far enough from every star apex row (stars, including r0) to smear its streaks over NULL_SMEAR
    spacings across the columns cols."""
    g = (CENTRE - cols) / (cols - c0)
    d = abs(r0 - inst.TRACE_ROW)
    steps = np.arange(np.ceil(d / NULL_RANGE), np.floor(d * NULL_RANGE) + 1)
    rows = inst.TRACE_ROW - np.sign(r0 - inst.TRACE_ROW) * steps
    gap = np.abs(rows[:, None] - np.asarray(stars + [r0])[None, :]) * (g.max() - g.min())
    return rows[(gap >= NULL_SMEAR * predicted_spacing(c0)).all(1)]


def null_score(z, keep, c0, r0, stars):
    """Detection score of fan (c0, r0): -log10 of the false-alarm probability of its profile's power from 2 rows to the
    largest searched spacing, relative to the mean of its null fans; None if the fan or too few null fans are
    testable."""
    band = np.linspace(1 / ((1 + WINDOW) * predicted_spacing(c0)), 0.5, BAND_STEPS)

    def band_power(r):
        x, y = line_profile(z, keep, fan_coordinate(z.shape, c0, r))
        return None if y is None else (periodogram(x, y, 1 / band).sum(), len(x))
    star = band_power(r0)
    if star is None:
        return None
    nulls = [n[0] for n in map(band_power, null_rows(c0, r0, stars, np.flatnonzero(keep.any(0)))) if n is not None]
    if len(nulls) < NULL_MIN:
        return None
    m = (0.5 - band[0]) * star[1]                                  # independent frequencies of the band
    return -np.log10(max(gammaincc(m, m * star[0] / np.mean(nulls)), 1e-300))


def model_period(z, keep, c0, r0):
    """Period across lines for the model of a detected fan: the searched spacing of largest periodogram power, doubled
    when it belongs to the half-spacing family."""
    _, sp, pred = fan_power(z, keep, c0, r0)
    return sp if sp >= HALF * pred else 2 * sp


def diff(n):
    """First-difference matrix ((n - 1) x n)."""
    return sparse.diags([-1.0, 1.0], [0, 1], shape=(n - 1, n))


def periodic_tie(nl, period):
    """Matrix of the differences between each line and the line one period further (linear interpolation), for nl
    lines one row apart."""
    n, f = int(period), period - int(period)
    j = np.arange(max(nl - n - 1, 0))
    rows = np.r_[j, j, j]
    return sparse.csr_matrix((np.r_[np.ones(len(j)), np.full(len(j), f - 1.0), np.full(len(j), -f)],
                              (rows, np.r_[j, j + n, j + n + 1])), shape=(len(j), nl))


def streak_model(img, w, fit, fans):
    """Model of the fans (c0, r0, P): a brightness per line along the columns, tied to the lines one period away
    (step 3), fitted to img on the pixels `fit`. Returns the model on all pixels and its number of parameters."""
    Bx = bspline_basis(inst.NCOL, KNOT)                                         # columns x splines
    nb = Bx.shape[1]
    kk = np.argsort(-Bx, axis=1)[:, :4]                                    # the (at most) 4 splines of each column
    bv = np.take_along_axis(Bx, kk, axis=1)
    cols = np.indices(img.shape)[1]
    entries, along, tie, offset = [], [], [], 0
    for c0, r0, period in fans:
        u = fan_coordinate(img.shape, c0, r0)
        j = np.floor(u).astype(int)
        j -= j.min()
        for dj, wt in ((0, 1.0 - (u - np.floor(u))), (1, u - np.floor(u))):
            for q in range(4):
                entries.append((offset + (j + dj)[..., None] * nb + kk[cols][..., q:q + 1],
                                (wt * bv[cols][..., q])[..., None]))
        nl = j.max() + 2
        along.append(sparse.kron(sparse.identity(nl), diff(nb)))          # coefficients ordered (line, spline)
        tie.append(sparse.kron(periodic_tie(nl, period), sparse.identity(nb)))
        offset += nl * nb
    pix = np.arange(img.size).reshape(img.shape)[..., None]
    A = sparse.csr_matrix((np.concatenate([v.ravel() for _, v in entries]),
                           (np.concatenate([np.broadcast_to(pix, i.shape).ravel() for i, _ in entries]),
                            np.concatenate([i.ravel() for i, _ in entries]))), shape=(img.size, offset))
    D, T = sparse.block_diag(along), sparse.block_diag(tie)
    P = (PENALTY * D.T @ D + TIE * T.T @ T).tocsr()
    y = img.ravel()

    def solve(wt):
        """Penalised least-squares coefficients for the pixel weights wt."""
        N = (A.T @ sparse.diags(wt) @ A).tocsr()
        scale = N.diagonal().sum() / offset
        if not scale > 0:
            return np.zeros(offset)
        return spsolve((N + scale * P + 1e-9 * scale * sparse.identity(offset)).tocsc(), A.T @ (wt * y))

    wt = np.where(fit, w, 0.0).ravel()
    theta = solve(wt)
    bad = (wt > 0) & (np.abs((y - A @ theta) * np.sqrt(wt)) > CLIP)
    if bad.any():
        theta = solve(np.where(bad, 0.0, wt))
    return (A @ theta).reshape(img.shape), offset


def remove(t, module, sources, L, w, protected):
    """Steps 1-4 for object t's 2D L with weights w: the streak model (zeros when no fan is detected) and a record of
    the test (candidate fans, fans detected, best score, model period; for a model also its parameters, fitted pixels,
    chi2 gain and rms S/N on the protected rows). protected: the target's protected rows (clean.target_rows)."""
    candidates = fan_points(t, module)
    info = {"id": t, "candidates": len(candidates), "fans": 0, "best_score": np.nan, "period": np.nan}
    model = np.zeros_like(L)
    if not candidates:
        return model, info
    left = left_out_rows(sources, protected)
    z, keep = snr_image(L, w, left)
    stars = star_rows(t)
    scores = [null_score(z, keep, c0, r0, stars) for c0, r0 in candidates]
    fans = [(c0, r0, model_period(z, keep, c0, r0)) for (c0, r0), sc in zip(candidates, scores)
            if sc is not None and sc > THRESHOLD]
    info.update(fans=len(fans), best_score=max([sc for sc in scores if sc is not None], default=np.nan),
                period=fans[0][2] if fans else np.nan)
    if fans:
        fit = (w > 0) & ~left[:, None]
        model, npar = streak_model(L, w, fit, fans)
        model = np.where(w > 0, model, 0.0)
        sw = np.sqrt(w)
        lo, hi = np.flatnonzero(protected)[[0, -1]]
        info.update(parameters=npar, fit_pixels=int(fit.sum()),
                    dchi2=float(np.sum((L * sw)[fit] ** 2) - np.sum(((L - model) * sw)[fit] ** 2)),
                    model_rms_target_rows=float(np.sqrt(np.mean((model * sw)[lo:hi + 1][w[lo:hi + 1] > 0] ** 2))))
    return model, info
