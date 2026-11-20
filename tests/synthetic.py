"""A small synthetic field in the pipeline's input format, for the end-to-end test.

1. Objects: one field at the equator, all targets. The emitter E (compact, redshift Z) has [O III] 5008, 4960 and
   H-beta lines. Its neighbour N (extended, no lines) lies DX columns along the dispersion and DY rows across it, so
   E's lines also fall on N's 2D, DY rows off its trace. Six more compact objects without lines lie far apart (noise
   targets for the finder's calibration).
2. 2D spectra: NROW x NCOL pixels of unit-variance Gaussian noise (WHT2D = 1, no continuum: SPEC2D = LINE2D), two
   module-A exposures covering the whole grid. E's and N's 2D spectra are cut from one detector image, offset by
   (DX, DY) pixels, so the two share the line's photons and noise, as overlapping 2D spectra do. Each line is a
   Gaussian with E's size across the dispersion and one column along it.
3. Image cutouts: 100 x 100 pixels of CUTOUT_PIX, north up, each object a circular Gaussian of its size. The catalogue
   offsets, the cutout WCS and the exposure tables (x0, y0) give the same geometry.
4. Object table with column names different from the pipeline's (mapped in the configuration) and a column note
   copied into the final catalogue; the output column status is renamed line_status.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

from grism_postproc.instrument import CUT_PER_GRISM, CUTOUT_PIX, DWAVE, GRISM_PIX, K_DISP, NCOL, NROW, TRACE_ROW, WAVE0
from grism_postproc.instrument import K_DISP_MODULE

Z = 6.0                                       # redshift of the emitter
LINES = {5008.240: 80.0, 4960.295: 27.0, 4862.683: 16.0}   # A: rest wavelength and total counts
SIZE = {"E": 1.2, "N": 5.0, "T": 1.2}         # Gaussian sigma (cutout pixels) of the emitter, neighbour, noise targets
DX, DY = 40, 1                                # N's offset in E's 2D (columns, rows)
SCALE = CUTOUT_PIX / 3600                     # deg per cutout pixel
COLUMNS = {"id": "objid", "field": "fieldname", "spectrum_2d": "spec_path", "image": "cutout_path", "survey": "survey",
           "mag": "mag_det", "x": "x_mosaic", "y": "y_mosaic", "background": "bkg", "bbox_xmin": "bx0",
           "bbox_xmax": "bx1", "bbox_ymin": "by0", "bbox_ymax": "by1", "matched": "has_det"}


def cutout(path, ra, dec, size, seed):
    """Write a 100 x 100 image cutout centred on (ra, dec) with a Gaussian source of sigma size (cutout pixels)."""
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix = ["RA---TAN", "DEC--TAN"], [ra, dec], [50.5, 50.5]
    w.wcs.cd = [[-SCALE, 0.0], [0.0, SCALE]]
    y, x = np.indices((100, 100), dtype=float)
    img = np.random.default_rng(seed).normal(0.0, 1e-3, (100, 100))
    img += np.exp(-((x - 49.5) ** 2 + (y - 49.5) ** 2) / (2 * size * size)) / (2 * np.pi * size * size)
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(img.astype(np.float32), w.to_header(), name="F356W")]).writeto(path)


def spectrum(path, L, x0, y0):
    """Write a 2D spectrum with LINE2D = SPEC2D = L, unit weights and two module-A exposures at detector (x0, y0)."""
    hdr = fits.Header({"WAVE_1": WAVE0, "D_WAVE": DWAVE})
    stats = fits.BinTableHDU.from_columns([
        fits.Column(name="name", format="10A", array=["e1", "e2"]),
        fits.Column(name="module", format="1A", array=["A", "A"]),
        fits.Column(name="x0", format="D", array=[x0, x0]), fits.Column(name="y0", format="D", array=[y0, y0]),
        fits.Column(name="wave_0", format="D", array=[WAVE0] * 2),
        fits.Column(name="wave_1", format="D", array=[WAVE0 + DWAVE * (NCOL - 1)] * 2)], name="STATS")
    data = L.astype(np.float32)
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data, hdr, name="SPEC2D"),
                  fits.ImageHDU(np.ones_like(data), name="WHT2D"), fits.ImageHDU(data, hdr, name="LINE2D"),
                  stats]).writeto(path)


def make(root):
    """Write the field into root; returns the configuration path and the truth (ids, 5008 column, z)."""
    (root / "data").mkdir()
    rng = np.random.default_rng(1)
    det = rng.normal(0.0, 1.0, (NROW + DY, NCOL + DX))            # E's 2D at its origin, N's at (DY, DX)
    r, c = np.indices(det.shape, dtype=float)
    sig = SIZE["E"] * CUTOUT_PIX / GRISM_PIX
    cols = {w: (w * (1 + Z) - WAVE0 * 1e4) / (DWAVE * 1e4) for w in LINES}
    for w, counts in LINES.items():
        det += counts / (2 * np.pi * sig) * np.exp(-(r - TRACE_ROW) ** 2 / (2 * sig * sig) - (c - cols[w]) ** 2 / 2)
    xiN, etaN = -DX / K_DISP * CUT_PER_GRISM * SCALE, DY * CUT_PER_GRISM * SCALE   # sky offset giving (DX, DY)
    objs = [("E", 0.0, 0.0, 24.0, det[:NROW, :NCOL], (1000.0, 1000.0)),
            ("N", xiN, etaN, 23.0, det[DY:, DX:], (1000.0 + DX / K_DISP_MODULE["A"], 1000.0 + DY))]
    objs += [(f"T{k}", 0.03 * (k + 1), -0.03 * (k + 1), 25.0, rng.normal(0.0, 1.0, (NROW, NCOL)),
              (3000.0 + 100 * k, 1000.0)) for k in range(6)]
    rows = []
    for k, (name, xi, eta, mag, L, (x0, y0)) in enumerate(objs):
        ra, dec, size = 150.0 + xi, eta, SIZE[name[0]]
        spec, cut = f"data/{name}_2d.fits", f"data/{name}_cutout.fits"
        cutout(root / cut, ra, dec, size, seed=k)
        spectrum(root / spec, L, x0, y0)
        x, y, h = 5000.0 - xi / SCALE, 5000.0 + eta / SCALE, 3 * size
        rows.append({"objid": 100 + k, "fieldname": "f1", "ra": ra, "dec": dec, "spec_path": spec, "cutout_path": cut,
                     "target": True, "survey": "synthetic", "mag_det": mag, "x_mosaic": x, "y_mosaic": y, "bkg": 0.0,
                     "bx0": int(x - h), "bx1": int(x + h) + 1, "by0": int(y - h), "by1": int(y + h) + 1,
                     "has_det": True, "note": name})
    pd.DataFrame(rows).to_parquet(root / "objects.parquet", index=False)
    cfg = root / "config.toml"
    cfg.write_text('[paths]\nobjects = "objects.parquet"\ndata_root = "."\n\n[columns]\n'
                   + "".join(f'{k} = "{v}"\n' for k, v in COLUMNS.items())
                   + '\n[catalogue]\ncopy_columns = ["note"]\n\n[output_columns]\nstatus = "line_status"\n')
    return cfg, {"emitter": 100, "neighbour": 101, "column_5008": cols[5008.240], "z": Z}
