"""Constants of the 2D grism products and images this pipeline reads, one set per instrument (INSTRUMENTS).

NIRCam WFSS F356W GRISMR is the default: one 2D spectrum per object of 31 rows across the dispersion and 901 columns
of 10 A from 3.1005 um, the object's trace on row 15. The configuration selects another set with [instrument] name
(config.load calls use()); every stage reads the constants at run time as attributes of this module
(instrument.NCOL), so the selection holds in every process.

To use 2D products of another size, wavelength grid or pixel scale, add a set to INSTRUMENTS (or override single
values in [instrument]). The image cutouts' own WCS gives their orientation and pixel scale wherever an image is
resampled; CUTOUT_PIX is used only to convert catalogue offsets in cutout pixels into grism pixels for neighbour
positions. The cutouts' x axis must run along the dispersion (increasing wavelength) and their y axis along the 2D
rows.
Per set:
- NROW, NCOL, TRACE_ROW, TRACE_ROWS: 2D grid and the object's trace row (TRACE_ROWS: the five rows of a 1D sum);
- WAVE0, DWAVE: um at column 0 and per column;
- GRISM_PIX, CUTOUT_PIX: arcsec per grism pixel and per image-cutout pixel;
- K_DISP: 2D columns per grism pixel of sky offset along the dispersion; K_DISP_MODULE: 2D columns per detector pixel
  of offset, per module;
- ALONG: the detector axis ("x" or "y") along which the grism disperses (STATS x0, y0 offsets: along, across);
- DEFAULT_MODULE: the module of every exposure when STATS has no module column (None: the column is required);
- IMAGE_HDU, EXT: extension names of the image cutouts and of the 2D spectra;
- RESPONSE: relative response (flux per count rate) per module, CSV with module, wavelength_um, relresponse; a path
  relative to the package or absolute ([instrument] response);
- LAMBDA_C, LSF: wavelength (A) at which velocity widths become columns; line spread function (columns, sigma);
- NEIGHBOUR_BOX, DY_MAX, MAX_DX: neighbour search box (deg) and the farthest neighbour across (rows) and along
  (columns) the dispersion whose light reaches a 2D.
"""
from __future__ import annotations

C_KMS = 299792.458                   # km/s: speed of light
O3, O3B, HB = 5008.240, 4960.295, 4862.683   # A: [O III] 5008, [O III] 4960 and H-beta (vacuum)
_EXT = {"spec": "SPEC2D", "line": "LINE2D", "weight": "WHT2D", "stats": "STATS"}

INSTRUMENTS = {
    "nircam_f356w_grismr": dict(          # EIGER / ASPIRE products (the validated default)
        NROW=31, NCOL=901, TRACE_ROW=15, TRACE_ROWS=slice(13, 18), WAVE0=3.1005, DWAVE=0.001,
        GRISM_PIX=0.0629, CUTOUT_PIX=0.03, K_DISP=0.981, K_DISP_MODULE={"A": 0.9764, "B": 0.9789}, ALONG="x",
        DEFAULT_MODULE=None, IMAGE_HDU="F356W", EXT=_EXT, RESPONSE="data/grismr_response.csv",
        LAMBDA_C=3.55e4, LSF=0.95, NEIGHBOUR_BOX=0.02, DY_MAX=17.0, MAX_DX=905.0),
    "roman_wfi_g150": dict(               # RomanXYZ coadds (spec_2d_*_comb.fits): 21 rows, trace on row 10, 10 A bins
        NROW=21, NCOL=1000, TRACE_ROW=10, TRACE_ROWS=slice(8, 13), WAVE0=0.9505, DWAVE=0.001,
        GRISM_PIX=0.11, CUTOUT_PIX=0.11, K_DISP=1.075, K_DISP_MODULE={"A": 1.075}, ALONG="y",
        DEFAULT_MODULE="A", IMAGE_HDU="DIRECT", EXT=_EXT, RESPONSE=None,
        LAMBDA_C=1.45e4, LSF=0.92, NEIGHBOUR_BOX=0.03, DY_MAX=12.0, MAX_DX=1004.0),
}
DEFAULT = "nircam_f356w_grismr"
NAME = None


def use(name=DEFAULT, **overrides):
    """Make the constants of instrument name (plus overrides, upper-case keys) the module's attributes."""
    global NAME
    if name not in INSTRUMENTS:
        raise ValueError(f"[instrument] name '{name}' is not one of {sorted(INSTRUMENTS)}")
    values = dict(INSTRUMENTS[name])
    unknown = set(overrides) - set(values)
    if unknown:
        raise ValueError(f"[instrument] has unknown keys {sorted(unknown)}; known: {sorted(values)}")
    values.update(overrides)
    globals().update(values)
    g = globals()
    g["WAVE0_A"], g["DWAVE_A"] = round(WAVE0 * 1e4, 6), round(DWAVE * 1e4, 6)   # A: the same grid, exact decimals
    g["CUT_PER_GRISM"] = GRISM_PIX / CUTOUT_PIX                                # cutout pixels per grism pixel
    NAME = name


use()
