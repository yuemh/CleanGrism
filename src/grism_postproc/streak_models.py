"""Bright-star streak models: step 0 of clean.py, chosen in the configuration so that it can be tested and replaced.

A streak model is a function model(t, module, sources, L, w, protected, **options) -> (streaks, info):
- t: the target's id; module: the module of its exposures ("A", "B" or "mixed"); sources: its neighbours
  (scene.load); L: its LINE2D (NROW x NCOL, 0 on invalid pixels); w: its weights (clean.weights); protected: its
  protected rows (clean.target_rows, one boolean per row);
- streaks: the streak image that the cleaning subtracts from L, with L's shape (zeros where there is none);
- info: a dict that becomes the target's row of clean/streaks.parquet (its keys are the model's own; "id" is added).
The configuration names the model in [streaks] model: one of MODELS, or "package.module:function" for any importable
function with this signature (for example a new model under test). [streaks] options are passed to it as keyword
arguments. The default is "jwst_fans" (streaks.py, the NIRCam model validated on EIGER and ASPIRE); "none" subtracts
nothing, for data without bright stars or as a baseline.
"""
from __future__ import annotations

import importlib

import numpy as np

from . import config, streaks

DEFAULT = "jwst_fans"


def none(t, module, sources, L, w, protected):
    """No streak model: zeros."""
    return np.zeros_like(L), {"model": "none"}


MODELS = {"jwst_fans": streaks.remove, "none": none}   # name: streak model function


def resolve(name):
    """The streak model function called name: a key of MODELS or "package.module:function"."""
    if name in MODELS:
        return MODELS[name]
    module, sep, function = name.partition(":")
    if not sep:
        raise ValueError(f"[streaks] model '{name}' is neither one of {sorted(MODELS)} nor 'package.module:function'")
    return getattr(importlib.import_module(module), function)


def remove(t, module, sources, L, w, protected):
    """Step 0 of clean.py with the configured streak model: (streak image, info with the target's id)."""
    cfg = config.CFG["streaks"]
    model, info = resolve(cfg["model"])(t, module, sources, L, w, protected, **cfg["options"])
    if model.shape != L.shape:
        raise ValueError(f"streak model '{cfg['model']}' of {t}: shape {model.shape}, expected {L.shape}")
    return model, {"id": t} | info
