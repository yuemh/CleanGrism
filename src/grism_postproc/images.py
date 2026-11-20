"""Readers of a 2D spectrum and an image cutout, and an object's line image: its detection-band light on the 2D grid.

The line image is the shape an emission line of the object takes in its 2D spectrum: the object's detection-band
(F356W) light inside its catalogue bounding box, background subtracted, clipped at zero and resampled onto
NROW x NROW grism pixels centred on the object (exact pixel-overlap rebinning; the cutout's own axes, columns along
the dispersion), normalised to unit sum. Module-B mirroring is applied by the stages that need it.
"""
from __future__ import annotations

import warnings

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from astropy.wcs.utils import proj_plane_pixel_scales

from . import instrument as inst


def stats_modules(st):
    """Module of each exposure of a STATS table: its module column, or instrument.DEFAULT_MODULE without one."""
    if "module" in st.names or inst.DEFAULT_MODULE is None:
        return np.array([str(m).strip() for m in st["module"]])
    return np.full(len(st), inst.DEFAULT_MODULE)

LINE_KEYS = ("ra", "dec", "x", "y", "background", "bbox_xmin", "bbox_xmax", "bbox_ymin", "bbox_ymax")


def spectrum(path):
    """SPEC2D, LINE2D and WHT2D of a 2D spectrum (float64), its header and the module of each exposure (STATS)."""
    with fits.open(path) as h:
        S, L, W = (np.asarray(h[inst.EXT[k]].data, dtype=float) for k in ("spec", "line", "weight"))
        modules = stats_modules(h[inst.EXT["stats"]].data)
        header = h[inst.EXT["line"]].header
    return S, L, W, header, modules


def image(path):
    """Detection-band image of a cutout (float64) and its header."""
    with fits.open(path) as h:
        return np.asarray(h[inst.IMAGE_HDU].data, dtype=float), h[inst.IMAGE_HDU].header


def line_image(row, data, header):
    """The object's line image (NROW x NROW, unit sum) from its object-table row and its cutout image and header;
    ValueError when the row has no complete detection-band match or no light in its box."""
    c = {k: float(row[k]) for k in LINE_KEYS}
    if not (bool(row["matched"]) and np.isfinite(list(c.values())).all()):
        raise ValueError("the catalogue row has no complete detection-band match")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)            # header fixes reported by astropy
        wcs = WCS(header).celestial
    xc, yc = (float(v) for v in wcs.world_to_pixel(SkyCoord(c["ra"], c["dec"], unit="deg")))
    dx, dy = np.abs(proj_plane_pixel_scales(wcs)) * 3600                     # arcsec per cutout pixel
    y, x = np.indices(data.shape, dtype=float)
    X, Y = c["x"] + (x - xc), c["y"] + (y - yc)                              # mosaic pixel of each cutout pixel
    box = (X >= c["bbox_xmin"]) & (X < c["bbox_xmax"]) & (Y >= c["bbox_ymin"]) & (Y < c["bbox_ymax"])
    light = np.where(box & np.isfinite(data), np.maximum(data - c["background"], 0.0), 0.0)
    out = (np.arange(inst.NROW + 1) - 0.5 - (inst.NROW - 1) / 2) * inst.GRISM_PIX           # grism pixel edges (arcsec)

    def overlap(e):
        """Overlap length of each grism pixel (rows) with each input pixel of edges e (columns)."""
        return np.maximum(0.0, np.minimum(out[1:, None], e[1:]) - np.maximum(out[:-1, None], e[:-1]))

    M = (overlap((np.arange(data.shape[0] + 1) - 0.5 - yc) * dy) @ (light / (dx * dy))
         @ overlap((np.arange(data.shape[1] + 1) - 0.5 - xc) * dx).T)
    if not (light.sum() > 0 and M.sum() > 0):
        raise ValueError("no detection-band light in the catalogue box")
    return M / M.sum()
