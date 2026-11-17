"""Trace models: the detector position of an object's spectral trace, from an instrument's polynomial coefficients.

This module is the only instrument-specific part of the trace geometry (traces.py uses its output). A trace model is
a function model(coefficients, x0, y0, module, wave) -> (along, across): the detector coordinates along and across
the dispersion of the trace of an object whose direct-image position in the exposure is (x0, y0), at the wavelengths
wave (um), for the exposure's module. The coefficients are read once by the model's loader. To use another grism,
add a model function and its loader here and name them in MODELS.

NIRCam GRISMR (nircam_grismr): the polynomials of F. Sun's NIRCam WFSS calibration, as used by the extraction that
made the EIGER and ASPIRE 2D spectra (sapphires_reduce/wfss/extract2d.py, grism_conf_preparation):
1. Dispersion: the detector x offset of the trace from x0 is a cubic in (wave - 3.95 um) whose coefficients are
   quadratic (cubic term: constant) in the field position (x0 - 1024, y0 - 1024) (DISPL_mod{A,B}_grismR.dat, 16
   coefficients).
2. Trace: the detector y offset from y0 is a quadratic in that x offset whose coefficients are cubic in the field
   position (DISP_<filter>_mod{A,B}_grismR.dat, 30 coefficients; <filter> is F322W2 for F356W).
GRISMR disperses along detector x (along = x, across = y); module B disperses towards decreasing x.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FIELD_CENTRE = 1024.0     # detector pixels: origin of the field-position terms
WAVE_CENTRE = 3.95        # um: origin of the wavelength terms of the NIRCam dispersion polynomial


def _field_poly(c, xp, yp, order):
    """Polynomial in the field position (xp, yp) with coefficients c, up to the given order (1, 2 or 3)."""
    terms = [np.ones_like(xp), xp, yp, xp ** 2, xp * yp, yp ** 2, xp ** 3, xp ** 2 * yp, xp * yp ** 2, yp ** 3]
    n = {1: 3, 2: 6, 3: 10}[order]
    return sum(ci * ti for ci, ti in zip(c[:n], terms[:n]))


def nircam_grismr(coefficients, x0, y0, module, wave):
    """Detector (x, y) of the NIRCam GRISMR trace at wavelengths wave (um) of an object at (x0, y0) in a module-module
    exposure; coefficients from load_nircam_grismr."""
    disp, trace = coefficients[module]
    xp, yp = float(x0) - FIELD_CENTRE, float(y0) - FIELD_CENTRE
    d = np.asarray(wave, float) - WAVE_CENTRE
    dx = (_field_poly(disp[0:6], xp, yp, 2) + _field_poly(disp[6:12], xp, yp, 2) * d
          + _field_poly(disp[12:15], xp, yp, 1) * d ** 2 + disp[15] * d ** 3)
    dy = (_field_poly(trace[0:10], xp, yp, 3) + _field_poly(trace[10:20], xp, yp, 3) * dx
          + _field_poly(trace[20:30], xp, yp, 3) * dx ** 2)
    return float(x0) + dx, float(y0) + dy


def load_nircam_grismr(directory, dispersion_filter="F322W2"):
    """{module: (16 dispersion coefficients, 30 trace coefficients)} from F. Sun's calibration files in directory."""
    def read(name):
        return pd.read_csv(Path(directory) / name, sep=r"\s+", comment="#").iloc[:, 0].to_numpy(float)
    return {m: (read(f"DISPL_mod{m}_grismR.dat"), read(f"DISP_{dispersion_filter}_mod{m}_grismR.dat")) for m in "AB"}


MODELS = {"nircam_grismr": (nircam_grismr, load_nircam_grismr)}   # name: (model function, coefficient loader)
