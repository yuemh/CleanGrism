"""The streak step of the cleaning is replaceable: [streaks] model chooses it."""
import numpy as np
import pytest

import synthetic
from grism_postproc import clean, config, streak_models


def constant(t, module, sources, L, w, protected, level=0.0):
    """A test streak model: the same level on every pixel."""
    return np.full_like(L, level), {"model": "constant", "level": level}


def test_streak_model_is_replaceable(tmp_path, monkeypatch):
    cfg, truth = synthetic.make(tmp_path)
    config.setup(cfg)
    assert config.CFG["streaks"] == {"model": "jwst_fans", "options": {}}
    t = truth["emitter"]
    inp = clean.load(t)
    L = np.nan_to_num(inp["T"]["L"])
    default = clean.clean_object(t, inp, L)                 # no bright star in the field: zeros, nothing changes
    monkeypatch.setitem(config.CFG, "streaks", {"model": "none", "options": {}})
    none = clean.clean_object(t, inp, L)
    assert not default["streaks"].any() and np.array_equal(default["clean"], none["clean"])
    assert none["streak_info"] == {"id": t, "model": "none"}
    monkeypatch.setitem(config.CFG, "streaks", {"model": "test_streak_models:constant", "options": {"level": 0.5}})
    custom = clean.clean_object(t, inp, L)
    assert np.all(custom["streaks"] == 0.5) and custom["streak_info"] == {"id": t, "model": "constant", "level": 0.5}
    with pytest.raises(ValueError):
        streak_models.resolve("no_such_model")
