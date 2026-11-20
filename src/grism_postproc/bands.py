"""Continuum bands and the smooth surface of a 2D (steps 4-5 of clean.py).

LINE2D is cut from a detector image whose continuum was subtracted, so every bright continuum leaves signed residual
bands along its trace, and a smooth large-scale residual remains.
1. Neighbours' continuum (neighbour_continuum_joint): per column, the continuum image C = SPEC2D - LINE2D is fitted
   with the target's own detection-band row profile (amount >= 0) and each bright neighbour's profile with its first
   two row derivatives (source_basis: the MAX_SOURCES brightest neighbours with magnitude <= MAGLIM and continuum S/N
   >= MIN_CONT_SNR), centred on the neighbour's row in that column (one row, or per module copy along its curved
   trace with a trace model); C minus the target's term is the neighbours' continuum.
2. Bands (band_model_simple): leftovers of the neighbours' continuum subtraction, modelled per column by the
   neighbours' continuum image and its two row derivatives with amounts predicted from the nearby columns, outside the
   target's rows and decided features, and filled across the target's rows from the rows just outside
   (band_fill_ratio). The steps are in its docstring.
3. Surface (smooth_surface_2d): a tensor-product cubic spline with a curvature penalty, fitted outside the target's
   protected rows and decided features.
Copied from explore/ownership/bands/band_model.py (the functions the cleaning uses, same arithmetic).
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline

from . import instrument as inst

MAGLIM, MIN_CONT_SNR, MAX_SOURCES = 25.0, 3.0, 5   # neighbours whose continuum is modelled (step 1)


def source_basis(sources, mags):
    """Bright neighbours whose continuum is detected (step 1), brightest first: id, magnitude and its copies, each a
    row profile at every target column (peak 1 per column) with the target columns it covers; mags: magnitude by
    object id."""
    out = []
    for s in sources:
        m = mags.get(s.id, np.nan)
        if not np.isfinite(m) or m > MAGLIM or s.cont_snr < MIN_CONT_SNR:
            continue
        copies = []
        for dy, cov in s.row_offsets():
            rows = np.arange(inst.NROW)[:, None]
            P = np.clip(np.asarray(s.prof[0](rows - (inst.TRACE_ROW + dy)[None, :]), float), 0, None)
            peak = P.max(0)
            cov = np.asarray(cov, bool) & (peak > 0)
            if cov.any():
                copies.append((P / np.where(peak > 0, peak, 1.0), cov))
        if copies:
            out.append({"id": int(s.id), "mag": float(m), "copies": copies})
    out.sort(key=lambda d: d["mag"])
    return out[:MAX_SOURCES]


def neighbour_continuum_joint(C, w, valid, prof_target, basis):
    """Continuum image of the neighbours only, and the target's: per column, C = a_T P_T + sum_s (b_s P_s + c_s P_s'
    + d_s P_s'') + rest with a_T >= 0 (the target's continuum, F356W profile) and free neighbour terms; returns
    C - a_T P_T and a_T P_T. Fitting the neighbours' profiles (with shift and width terms) jointly keeps their wings out
    of the target's term, so removing the target leaves no notch."""
    PT = np.clip(prof_target, 0, None)
    PT = PT / PT.max() if PT.max() > 0 else PT
    comps = []
    for b in basis:
        for P, cov in b["copies"]:
            d1 = np.gradient(P, axis=0)
            comps.append((cov, [P, d1, np.gradient(d1, axis=0)]))
    CT = np.zeros_like(C)
    for c in range(inst.NCOL):
        ww = np.where(valid[:, c], w[:, c], 0.0)
        if (ww > 0).sum() < 8:
            continue
        cols_X = [PT]
        for cov, cc in comps:
            if cov[c]:
                cols_X += [v[:, c] for v in cc]
        X = np.stack(cols_X, 1)
        A = X.T @ (X * ww[:, None])
        try:
            p = np.linalg.lstsq(A, X.T @ (ww * C[:, c]), rcond=1e-10)[0]
        except np.linalg.LinAlgError:
            continue
        if p[0] > 0:
            CT[:, c] = p[0] * PT
    return C - CT, CT


def band_model_simple(L, w, valid, exclude, B, tdom, target_rows, sigma=3.0, min_info=0.2, clip=5.0,
                      taper=(10.0, 30.0), own_chi2=14.16, never_worse=True, fill_guard=1.5):
    """Leftover bands of the neighbours' continuum, in five steps.
    1. Shapes: the neighbours' continuum image B and its first and second derivatives along the rows (a band left too
       bright, shifted, or too wide).
    2. Fit pixels: valid, outside `exclude` (decided line features), outside the target's rows, and not where the
       target's own continuum dominates (tdom).
    3. Amounts per column: weighted least squares of the three shapes on the fit pixels of the nearby columns
       (Gaussian weights of `sigma` columns), the column itself left out, so the model never follows a column's own
       noise; before that, one clip of pixels beyond `clip` times the column's robust scatter around its own fit. A
       column whose own fit differs from that prediction by more than
       3 sigma (chi2 >= own_chi2 for the three amounts) keeps its own fit. A column takes part only if its fit pixels
       hold at least min_info of its band information.
    4. Model = amounts x shapes outside the target's rows, faded in from neighbours'-continuum S/N taper[0] to taper[1],
       zero on tdom pixels; with never_worse a column keeps it only if it lowers the misfit of the pixels it touches
       (each pixel's contribution capped beyond 5 sigma).
    5. The target's rows: filled from the rows just outside them (band_fill_ratio).
    Returns the model and per-column diagnostics."""
    sw = np.sqrt(np.where(valid, w, 0.0))
    rows = np.asarray(target_rows, bool)
    d1 = np.gradient(B, axis=0)
    X = np.stack([B, d1, np.gradient(d1, axis=0)], 0)                              # (3, rows, columns)
    fit = valid & ~exclude & ~tdom & ~rows[:, None] & (w > 0)
    W = np.where(fit, w, 0.0)
    info_all = (np.where(valid, w, 0.0) * B ** 2).sum(0)
    usable = (info_all > 0) & ((W * B ** 2).sum(0) >= min_info * info_all)
    half = int(np.ceil(3 * sigma))
    ker = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)

    def solve_all(Wt):
        A = np.einsum("krc,rc,lrc->ckl", X, Wt, X) * usable[:, None, None]         # each column's normal equations
        b = np.einsum("krc,rc,rc->ck", X, Wt, L) * usable[:, None]
        # nearby columns, column itself left out
        As = np.stack([np.stack([np.convolve(A[:, i, j], ker, mode="same") for j in range(3)], -1)
                       for i in range(3)], 1) - A
        bs = np.stack([np.convolve(b[:, i], ker, mode="same") for i in range(3)], -1) - b
        info = np.where(usable, (Wt * B ** 2).sum(0), 0.0)
        pooled = np.convolve(info, ker, mode="same") - info
        has = (info_all > 0) & (pooled >= min_info * info_all)
        s = np.zeros((inst.NCOL, 3)); Vs = np.zeros((inst.NCOL, 3, 3))
        for c in np.flatnonzero(has):
            if np.linalg.cond(As[c]) < 1e10:
                Vs[c] = np.linalg.inv(As[c]); s[c] = Vs[c] @ bs[c]
            else:
                has[c] = False
        return A, b, s, Vs, has

    A, b, s, Vs, has = solve_all(W)
    # one clipping pass against each column's own fit, at clip x the column's robust scatter (at least clip sigma)
    p0 = np.zeros((inst.NCOL, 3))
    for c in np.flatnonzero(usable):
        if np.linalg.cond(A[c]) < 1e10:
            p0[c] = np.linalg.solve(A[c], b[c])
    r = (L - np.einsum("krc,ck->rc", X, p0)) * sw
    scale = np.array([1.4826 * np.median(np.abs(r[W[:, c] > 0, c])) if (W[:, c] > 0).any() else 0.0
                      for c in range(inst.NCOL)])
    W = np.where((W > 0) & (np.abs(r) > clip * np.maximum(1.0, scale)[None, :]), 0.0, W)
    A, b, s, Vs, has = solve_all(W)
    amounts = s.copy()
    own = np.zeros(inst.NCOL, bool)
    for c in np.flatnonzero(has & usable):
        if np.linalg.cond(A[c]) >= 1e10:
            continue
        V = np.linalg.inv(A[c]); p_ = V @ b[c]; d = p_ - s[c]
        if float(d @ np.linalg.solve(V + Vs[c], d)) >= own_chi2:
            amounts[c] = p_; own[c] = True
    fade = np.clip((np.abs(B) * sw - taper[0]) / (taper[1] - taper[0]), 0.0, 1.0)
    model = np.einsum("krc,ck->rc", X, amounts) * has[None, :] * fade * ~tdom * ~rows[:, None]
    model = np.where(valid, model, 0.0)
    rejected = np.zeros(inst.NCOL, bool)
    if never_worse:
        def rho(x):
            a = np.abs(x)
            return np.where(a < 5.0, x * x, 10.0 * a - 25.0)
        touched = (model != 0) & valid
        before = np.where(touched, rho(L * sw), 0.0).sum(0)
        after = np.where(touched, rho((L - model) * sw), 0.0).sum(0)
        rejected = touched.any(0) & (after >= before)
        model[:, rejected] = 0.0
    model = np.where(valid, band_fill_ratio(model, B, rows, max_inside=fill_guard), 0.0)
    return model, {"columns": int(has.sum()), "own_columns": int(own.sum()), "rejected_columns": int(rejected.sum())}


def band_fill_ratio(model, B, rows, max_inside=1.5, floor=1e-30):
    """The band model filled on `rows` (the target's rows), where it is empty, from outside those rows only: per column,
    the model's ratio to the neighbours' continuum image B on the rows just below and above `rows` is interpolated
    linearly across them (one side only: that ratio) and multiplied by B, so the fill fades as the neighbours'
    continuum fades. A column stays empty when the neighbours' continuum inside `rows` is more than max_inside times
    brighter than on the edge rows (that light is never measured outside the target's rows)."""
    out = model.copy()
    idx = np.flatnonzero(rows)
    lo, hi = idx.min() - 1, idx.max() + 1
    nrow = model.shape[0]
    def ratio(r, c):
        return model[r, c] / B[r, c] if abs(B[r, c]) > floor else 0.0
    for c in range(model.shape[1]):
        edge = max(abs(B[lo, c]) if lo >= 0 else 0.0, abs(B[hi, c]) if hi < nrow else 0.0)
        if np.abs(B[idx, c]).max() > max_inside * edge:
            continue
        if lo >= 0 and hi < nrow:
            q = np.interp(idx, [lo, hi], [ratio(lo, c), ratio(hi, c)])
        elif lo >= 0:
            q = np.full(idx.size, ratio(lo, c))
        elif hi < nrow:
            q = np.full(idx.size, ratio(hi, c))
        else:
            continue
        empty = model[idx, c] == 0
        out[idx[empty], c] = (q * B[idx, c])[empty]
    return out


def inpaint_rows(img, valid):
    """Invalid pixels filled by linear interpolation along each row (dispersion direction) from valid pixels."""
    out = img.copy()
    x = np.arange(img.shape[1])
    for r in range(img.shape[0]):
        ok = valid[r]
        if ok.sum() >= 2 and (~ok).any():
            out[r, ~ok] = np.interp(x[~ok], x[ok], img[r, ok])
    return out


def bspline_basis(n, spacing):
    """Cubic B-spline basis on 0..n-1 with uniform knots every `spacing` pixels (extended past both ends)."""
    x = np.arange(n, dtype=float)
    lo, hi = -spacing, n - 1 + spacing
    inner = np.arange(lo, hi + spacing, spacing)
    t = np.r_[[inner[0]] * 3, inner, [inner[-1]] * 3]
    m = len(t) - 4
    B = np.nan_to_num(np.stack([BSpline(t, np.eye(m)[i], 3, extrapolate=False)(x) for i in range(m)], 1))
    keep = B.sum(0) > 1e-8
    return B[:, keep]


def smooth_surface_2d(img, w, valid, exclude, kx=40, ky=6, lam=1.0, clip=5.0):
    """Masked 2D spline (tensor product of cubic B-splines, knots every kx columns and ky rows) fitted to img with
    weights w on valid pixels outside `exclude`, with a second-difference penalty along both axes (strength lam
    relative to the data information) so masked gaps stay smooth, and one 5-sigma clipping pass. Returns the surface and
    the number of fitted parameters."""
    By, Bx = bspline_basis(inst.NROW, ky), bspline_basis(inst.NCOL, kx)
    ny, nx = By.shape[1], Bx.shape[1]
    W = np.where(valid & ~exclude, w, 0.0)
    sw = np.sqrt(np.where(valid, w, 0.0))

    def solve(W):
        # normal equations with the Kronecker structure, A[(i,j),(k,l)] = sum_r By[r,i] By[r,k] sum_c W[r,c] Bx[c,j]
        # Bx[c,l], as batched matrix products of the row blocks (same sums, ~45x faster than one einsum)
        Mx = np.matmul(Bx.T[None, :, :], W[:, :, None] * Bx[None, :, :])
        A = np.einsum("ri,rk,rjl->ijkl", By, By, Mx, optimize=True).reshape(ny * nx, ny * nx)
        b = (By.T @ (W * img) @ Bx).reshape(-1)
        Dy, Dx = np.diff(np.eye(ny), 2, axis=0), np.diff(np.eye(nx), 2, axis=0)
        P = np.kron(Dy.T @ Dy, np.eye(nx)) + np.kron(np.eye(ny), Dx.T @ Dx)
        scale = np.trace(A) / A.shape[0]
        if not scale > 0:
            return np.zeros((inst.NROW, inst.NCOL))
        M = A + lam * scale * P + 1e-9 * scale * np.eye(A.shape[0])
        try:
            theta = np.linalg.solve(M, b)
        except np.linalg.LinAlgError:
            theta = np.linalg.lstsq(M, b, rcond=1e-12)[0]
        return By @ theta.reshape(ny, nx) @ Bx.T

    S = solve(W)
    bad = (W > 0) & (np.abs((img - S) * sw) > clip)
    if bad.any():
        S = solve(np.where(bad, 0.0, W))
    return np.where(valid, S, 0.0), ny * nx
