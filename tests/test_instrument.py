"""Instrument selection: NIRCam is the default; [instrument] selects another set of constants for every stage."""
import numpy as np
import pytest
from astropy.io import fits

from grism_postproc import config, images, instrument, scene


@pytest.fixture(autouse=True)
def nircam_after():
    yield
    instrument.use()                                         # later tests see the default again


def cfg_with(tmp_path, section):
    (tmp_path / "objects.csv").write_text("x\n")
    (tmp_path / "cfg.toml").write_text(f'[paths]\nobjects = "objects.csv"\ndata_root = "."\n{section}')
    return tmp_path / "cfg.toml"


def test_default_is_nircam(tmp_path):
    config.load(cfg_with(tmp_path, ""))
    assert instrument.NAME == "nircam_f356w_grismr"
    assert (instrument.NROW, instrument.NCOL, instrument.TRACE_ROW, instrument.WAVE0_A) == (31, 901, 15, 31005.0)


def test_roman_selected_by_configuration(tmp_path):
    (tmp_path / "resp.csv").write_text("module,wavelength_um,relresponse\nA,1.0,2.0\nA,1.5,1.0\n")
    cfg = config.load(cfg_with(tmp_path, '[instrument]\nname = "roman_wfi_g150"\nresponse = "resp.csv"\n'
                                         'cutout_pix = 0.1075\n'))
    assert instrument.NAME == "roman_wfi_g150" and cfg["instrument"]["response"] == str(tmp_path / "resp.csv")
    assert (instrument.NROW, instrument.NCOL, instrument.TRACE_ROW, instrument.ALONG) == (21, 1000, 10, "y")
    assert instrument.CUT_PER_GRISM == pytest.approx(0.11 / 0.1075)
    from grism_postproc import identity
    r = identity.resp()
    assert np.array_equal(r["B"][1], r["A"][1])              # one roll: module B falls back to module A's curve


def test_unknown_instrument_or_key(tmp_path):
    with pytest.raises(ValueError):
        config.load(cfg_with(tmp_path, '[instrument]\nname = "nirspec"\n'))
    with pytest.raises(ValueError):
        config.load(cfg_with(tmp_path, '[instrument]\nname = "roman_wfi_g150"\nnrows = 3\n'))


def test_roman_stats_without_module_and_offsets_along_y(tmp_path):
    instrument.use("roman_wfi_g150")
    st = fits.BinTableHDU.from_columns([fits.Column(name="name", format="10A", array=np.array(["e1", "e2"])),
                                        fits.Column(name="x0", format="D", array=np.array([100.0, 200.0])),
                                        fits.Column(name="y0", format="D", array=np.array([1000.0, 1100.0]))]).data
    assert list(images.stats_modules(st)) == ["A", "A"]
    t = {"name": np.array(["e1", "e2"]), "x0": np.array([100.0, 200.0]), "y0": np.array([1000.0, 1100.0])}
    n = {"name": np.array(["e1", "e2"]), "x0": np.array([103.0, 203.0]), "y0": np.array([1040.0, 1140.0])}
    assert scene.stats_offset(t, n) == (40.0, 3.0)           # G150 disperses along detector y: (along, across)
    instrument.use()
    assert scene.stats_offset(t, n) == (3.0, 40.0)           # NIRCam GRISMR along x
