"""Configuration and object table: column mapping, defaults and input checks."""
import pandas as pd
import pytest

from grism_postproc import config


def write(tmp_path, table, columns=""):
    """A configuration with an object table and optional [columns] lines; returns its path."""
    table.to_csv(tmp_path / "objects.csv", index=False)
    (tmp_path / "cfg.toml").write_text(f'[paths]\nobjects = "objects.csv"\ndata_root = "data"\n[columns]\n{columns}')
    return tmp_path / "cfg.toml"


def table(**renamed):
    """A two-object table with the default column names, some renamed."""
    row = {v[1]: 0 for v in config.COLUMNS.values()} | {"spectrum_2d_path": "a.fits", "image_3band_path": "b.fits",
                                                          "group_id": "f", "dataset": "s"}
    t = pd.DataFrame([row, row]).assign(object_row=[3, 7])
    return t.rename(columns=renamed)


def test_mapping_and_paths(tmp_path):
    cfg = config.load(write(tmp_path, table(object_row="objid", ra="RA_deg"), 'id = "objid"\nra = "RA_deg"\n'))
    obj = config.objects(cfg)
    assert list(obj.index) == [3, 7] and list(obj.columns[:4]) == ["id", "field", "ra", "dec"]
    assert obj.spectrum_2d.iloc[0] == str(tmp_path / "data/a.fits")
    assert cfg["catalogue"]["copy_columns"] == [] and cfg["ranker"]["fold"] == ""


def test_missing_column(tmp_path):
    with pytest.raises(ValueError, match="lacks columns: ra"):
        config.objects(config.load(write(tmp_path, table().drop(columns="ra"))))


def test_ids_unique_non_negative(tmp_path):
    with pytest.raises(ValueError, match="unique non-negative"):
        config.objects(config.load(write(tmp_path, table().assign(object_row=[-1, 2]))))
    with pytest.raises(ValueError, match="unique non-negative"):
        config.objects(config.load(write(tmp_path, table().assign(object_row=[5, 5]))))


def test_trace_section_is_checked(tmp_path):
    cfg = write(tmp_path, table())
    text = cfg.read_text().replace("[columns]", "[trace]\nmodel = \"{}\"\ncalibration = \"cal\"\n[columns]")
    cfg.write_text(text.format("no_such_model"))
    with pytest.raises(ValueError, match="is not one of"):
        config.load(cfg)
    cfg.write_text(text.format("nircam_grismr"))
    with pytest.raises(ValueError, match="calibration folder"):
        config.load(cfg)
    (tmp_path / "cal").mkdir()
    assert config.load(cfg)["trace"]["calibration"] == str(tmp_path / "cal")
