"""Trace geometry (traces.py) with toy trace models whose answers are known exactly."""
import numpy as np

import synthetic
import pytest

from grism_postproc import bands, clean, config, trace_models, traces
from grism_postproc.instrument import DWAVE, NCOL, TRACE_ROW, WAVE0
from grism_postproc.instrument import K_DISP_MODULE
from grism_postproc.scene import Source

CURVE = 2e-6              # rows per detector pixel^2: curvature of the toy trace around the object's own position


def toy(coefficients, x0, y0, module, wave):
    """A trace one detector pixel per 1/K_DISP columns along x, curving across as CURVE (x - x0)^2."""
    along = x0 + (np.asarray(wave) - WAVE0) / DWAVE / K_DISP_MODULE[module]
    return along, y0 + CURVE * (along - x0) ** 2


def straight(coefficients, x0, y0, module, wave):
    """A straight trace along x, 1/K_DISP detector pixels per column: the geometry of the constant offsets."""
    along = x0 + (np.asarray(wave) - WAVE0) / DWAVE / K_DISP_MODULE[module]
    return along, np.full(along.shape, float(y0))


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


def test_straight_traces_reproduce_the_constant_offsets(tmp_path, monkeypatch):
    # with straight traces the neighbour is DX columns and DY rows away everywhere, as the exposure tables say, so the
    # cleaning of both objects must not change
    cfg, truth = synthetic.make(tmp_path)
    config.setup(cfg)
    traces.stats.cache_clear()
    runs = []
    for model in (None, "straight"):
        if model:
            monkeypatch.setitem(config.CFG, "trace", {"model": model})
            monkeypatch.setattr(traces, "model", lambda: (straight, None))
        runs.append({})
        for t in (truth["emitter"], truth["neighbour"]):
            inp = clean.load(t)
            assert [s.copies is not None for s in inp["sources"]] == [model is not None]
            runs[-1][t] = clean.clean_object(t, inp, np.nan_to_num(inp["T"]["L"]))
    for t, a in runs[0].items():
        b = runs[1][t]
        assert [f["decision"] for f in a["feats"]] == [f["decision"] for f in b["feats"]]
        assert np.array_equal(a["decision"], b["decision"]) and np.allclose(a["clean"], b["clean"], rtol=0, atol=1e-9)
    traces.stats.cache_clear()


def test_continuum_profile_follows_the_trace():
    # a neighbour whose row offset runs from -5 to +5 along the 2D: its continuum profile peaks on that row
    dr = np.linspace(-5.0, 5.0, NCOL)
    cov = np.ones(NCOL, bool)
    curved = Source(1, np.nan, np.nan, (lambda x: np.exp(-0.5 * x ** 2),), cov, (0, NCOL - 1), 10.0, None,
                    [("A", np.arange(NCOL, dtype=float), dr, cov)])
    [b] = bands.source_basis([curved], {1: 20.0})
    [(P, covered)] = b["copies"]
    assert covered.all() and (np.abs(P.argmax(0) - (TRACE_ROW + dr)) <= 0.5).all()


def test_roman_placeholder_trace(tmp_path, monkeypatch):
    # the placeholder refuses unless the nominal geometry is asked for; then it is a straight trace whose dispersion
    # turns the neighbour's detector offset into a column offset, and its row offset is the detector offset across
    with pytest.raises(NotImplementedError):
        trace_models.load_roman_g150(tmp_path)
    coefficients = trace_models.load_roman_g150(tmp_path, nominal=True)
    cfg, truth = synthetic.make(tmp_path)
    config.setup(cfg)
    monkeypatch.setattr(traces, "model", lambda: (trace_models.roman_g150, coefficients))
    traces.stats.cache_clear()
    x = np.array([100.0, 500.0])
    [(module, col, row)] = traces.copies(truth["emitter"], truth["neighbour"], x)
    shift = synthetic.DX / K_DISP_MODULE["A"] * trace_models.ROMAN_DISPERSION / DWAVE   # detector pixels -> columns
    assert module == "A" and np.allclose(col, x - shift) and np.allclose(row, synthetic.DY)
    traces.stats.cache_clear()
