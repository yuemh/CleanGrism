"""Trace geometry: where a neighbour's light lies in a target's 2D spectrum, column by column, from curved traces.

Each object's 2D spectrum is cut along its own trace and combines several exposures. In an exposure that two objects
share, both traces are known on the same detector: the detector coordinates along and across the dispersion at every
wavelength of the 2D grid (trace_models.py, from each object's position in that exposure, STATS x0 and y0). At column
c of the target's 2D, the target's trace is at the detector coordinate along_t(c); the neighbour's trace reaches the
same coordinate at column c_n of its own 2D (along_n(c_n) = along_t(c)), where it lies at across_n(c_n). In the
target's 2D the neighbour's light at column c is therefore on row TRACE_ROW + across_n(c_n) - across_t(c), with the
wavelength of column c_n. This replaces the constant offsets (dx, dy) of scene.py, which ignore that traces are
tilted and curved differently at different detector positions.
1. Exposure traces (exposures): from the object's STATS rows (exposure name, module, x0, y0) and the configured trace
   model ([trace] model and calibration), the along and across coordinates at every column of an extended grid
   (EXTEND x the 2D's columns, so that neighbours whose light falls beyond the 2D's wavelength range are placed too).
   Only the small STATS rows are cached (at most CACHE objects per process); the traces are evaluated when needed, so
   memory stays bounded however many neighbours a worker visits.
2. Copies (copies): for columns x of the target's 2D and one neighbour, one copy per module shared by both objects
   (each module disperses in its own direction): the neighbour's own column and its row offset in the target's 2D,
   averaged over that module's shared exposures, as the 2D averages its exposures.
The trace model is the only instrument-specific input; without a [trace] section the pipeline keeps constant offsets.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import config, scene, trace_models
from . import instrument as inst

EXTEND = 3                # the trace is evaluated on columns -NCOL .. 2 NCOL (EXTEND x the 2D's width)
CACHE = 4096              # objects whose STATS rows each process keeps (a few kB each)
_MODEL = {}


def cols():
    """The extended column grid on which traces are evaluated: -NCOL .. (EXTEND - 1) NCOL."""
    return np.arange(-inst.NCOL, (EXTEND - 1) * inst.NCOL, dtype=float)


def enabled():
    """Whether the configuration names a trace model."""
    return bool(config.CFG.get("trace", {}).get("model"))


def model():
    """(trace function, coefficients) of the configured trace model, loaded once per process."""
    if "model" not in _MODEL:
        cfg = config.CFG["trace"]
        function, loader = trace_models.MODELS[cfg["model"]]
        _MODEL["model"] = (function, loader(cfg["calibration"], **cfg.get("options", {})))
    return _MODEL["model"]


@lru_cache(maxsize=CACHE)
def stats(t):
    """{exposure name: (module, x0, y0)} of object t (its STATS rows)."""
    st = scene.read_stats(config.OBJ.at[t, "spectrum_2d"])
    return {n: (m, x0, y0) for n, m, x0, y0 in zip(st["name"], st["module"], st["x0"], st["y0"])}


def exposures(t, names):
    """{exposure name: (module, along, across)} of object t's trace in the exposures names, on the columns COLS."""
    function, coefficients = model()
    wave = inst.WAVE0 + inst.DWAVE * cols()
    st = stats(t)
    return {n: (st[n][0], *function(coefficients, st[n][1], st[n][2], st[n][0], wave)) for n in names}


def copies(t, n, x):
    """[(module, neighbour column, row offset)] of neighbour n in target t's 2D at columns x (arrays of len(x)): one
    copy per module with exposures shared by both, averaged over those exposures; [] without shared exposures."""
    shared = sorted(stats(t).keys() & stats(n).keys())
    et, en = exposures(t, shared), exposures(n, shared)
    x = np.asarray(x, float)
    per_module, grid = {}, cols()
    for name in shared:
        module, along_t, across_t = et[name]
        _, along_n, across_n = en[name]
        order = np.argsort(along_n)
        cn = np.interp(np.interp(x, grid, along_t), along_n[order], grid[order])
        per_module.setdefault(module, []).append((cn, np.interp(cn, grid, across_n) - np.interp(x, grid, across_t)))
    return [(m, np.mean([v[0] for v in vs], 0), np.mean([v[1] for v in vs], 0)) for m, vs in sorted(per_module.items())]
