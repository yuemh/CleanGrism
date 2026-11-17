"""Trace geometry (traces.py) with a toy trace model whose answer is known exactly."""
import numpy as np

import synthetic
from grism_postproc import config, traces
from grism_postproc.instrument import DWAVE, WAVE0
from grism_postproc.scene import K_DISP_MODULE

CURVE = 2e-6              # rows per detector pixel^2: curvature of the toy trace around the object's own position


def toy(coefficients, x0, y0, module, wave):
    """A trace one detector pixel per 1/K_DISP columns along x, curving across as CURVE (x - x0)^2."""
    along = x0 + (np.asarray(wave) - WAVE0) / DWAVE / K_DISP_MODULE[module]
    return along, y0 + CURVE * (along - x0) ** 2


def test_copies_of_a_neighbour(tmp_path, monkeypatch):
    cfg, truth = synthetic.make(tmp_path)
    config.setup(cfg)
    monkeypatch.setattr(traces, "model", lambda: (toy, None))
    traces.stats.cache_clear()
    x = np.array([100.0, 500.0])
    [(module, col, row)] = traces.copies(truth["emitter"], truth["neighbour"], x)
    # the neighbour sits DX columns further along: its own column is DX lower; across, its trace is DY rows away plus
    # the difference of the two curvatures at the same detector x
    a = x / K_DISP_MODULE["A"]                                       # detector x - x0 of the emitter's trace
    b = a - synthetic.DX / K_DISP_MODULE["A"]                        # and of the neighbour's
    assert module == "A"
    assert np.allclose(col, x - synthetic.DX)
    assert np.allclose(row, synthetic.DY + CURVE * (b ** 2 - a ** 2))
    traces.stats.cache_clear()
