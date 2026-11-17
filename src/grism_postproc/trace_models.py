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

Roman WFI G150 (roman_g150): a PLACEHOLDER until the Roman trace model is delivered. Its loader is where that model
will be read from the [trace] calibration folder; the real model will also need each exposure's detector (WFI01 to
WFI18), which STATS will then have to carry. Until then the loader gives only a nominal geometry, and only when
the configuration asks for it ([trace] options = {nominal = true}), so that no run uses it by mistake: a straight
trace along detector +x with constant dispersion ROMAN_DISPERSION, the object's direct-image position falling at
ROMAN_REF_WAVE. One roll angle only: every exposure's STATS module is A (no mirrored copies).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FIELD_CENTRE = 1024.0     # detector pixels: origin of the field-position terms
WAVE_CENTRE = 3.95        # um: origin of the wavelength terms of the NIRCam dispersion polynomial
ROMAN_DISPERSION = 0.001085   # um per detector pixel: placeholder Roman G150 first order (R = 461 lambda, 2 pixels)
ROMAN_REF_WAVE = 1.465        # um: placeholder wavelength at the object's direct-image position (G150 centre)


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


def roman_g150(coefficients, x0, y0, module, wave):
    """PLACEHOLDER: detector (x, y) of a Roman WFI G150 first-order trace at wavelengths wave (um) of an object at
    (x0, y0): a straight trace along +x with the dispersion and reference wavelength of load_roman_g150 (module is not
    used)."""
    along = float(x0) + (np.asarray(wave, float) - coefficients["ref_wave"]) / coefficients["dispersion"]
    return along, np.full(along.shape, float(y0))


def load_roman_g150(directory, nominal=False, dispersion=ROMAN_DISPERSION, ref_wave=ROMAN_REF_WAVE):
    """PLACEHOLDER reader of the Roman G150 trace model: {"dispersion": um per pixel, "ref_wave": um} of the nominal
    straight trace, given only with nominal = True; the delivered model will be read from directory instead."""
    if not nominal:
        raise NotImplementedError("the Roman WFI G150 trace model is not available yet; [trace] options = "
                                  "{nominal = true} selects the placeholder straight trace (tests, simulations)")
    return {"dispersion": float(dispersion), "ref_wave": float(ref_wave)}


MODELS = {"nircam_grismr": (nircam_grismr, load_nircam_grismr),     # name: (model function, coefficient loader)
          "roman_g150": (roman_g150, load_roman_g150)}
