"""Configuration (one TOML file) and the object table every stage reads.

The object table has one row per catalogue object: the targets (objects whose 2D spectra are cleaned, searched and
classified) and every other catalogued object of their fields (neighbours, whose light can reach a target's 2D).
[columns] maps the pipeline's column names (COLUMNS below) to the names in your table, so a catalogue made by another
builder is used without renaming. File paths in the table may be absolute or relative to [paths].data_root; paths in
the configuration file itself may be absolute or relative to the file.
"""
from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

from . import instrument, trace_models

COLUMNS = {   # pipeline name: (meaning, default column name, required)
    "id": ("unique integer object identifier", "object_row", True),
    "field": ("field identifier; neighbours are searched within the same field", "group_id", True),
    "ra": ("right ascension (deg)", "ra", True),
    "dec": ("declination (deg)", "dec", True),
    "spectrum_2d": ("path of the object's 2D spectrum FITS (empty when it has none)", "spectrum_2d_path", True),
    "image": ("path of the object's image cutout FITS with the detection band", "image_3band_path", True),
    "target": ("true for objects to process; the others are neighbours only", "target", True),
    "survey": ("group for the line finder's noise calibration (e.g. the survey)", "dataset", True),
    "mag": ("detection-band (F356W) AB magnitude", "F356W_kron_mag_ab", True),
    "x": ("x position in the detection mosaic (pixels)", "F356W_x", True),
    "y": ("y position in the detection mosaic (pixels)", "F356W_y", True),
    "background": ("local background of the detection band (image units)", "F356W_local_background", True),
    "bbox_xmin": ("detection segment bounding box, mosaic pixels", "F356W_bbox_xmin", True),
    "bbox_xmax": ("", "F356W_bbox_xmax", True),
    "bbox_ymin": ("", "F356W_bbox_ymin", True),
    "bbox_ymax": ("", "F356W_bbox_ymax", True),
    "matched": ("true when the detection-band measurements exist", "F356W_matched", True),
}


def load(path):
    """The configuration as a dict, with defaults filled in and its paths made absolute."""
    path = Path(path).resolve()
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    base = path.parent
    paths = cfg.setdefault("paths", {})
    for key in ("objects", "data_root"):
        if key not in paths:
            raise ValueError(f"{path}: [paths] needs '{key}'")
        paths[key] = str((base / paths[key]).resolve())
    cfg["columns"] = {k: cfg.get("columns", {}).get(k, v[1]) for k, v in COLUMNS.items()} | {
        k: v for k, v in cfg.get("columns", {}).items() if k not in COLUMNS}
    cfg.setdefault("ranker", {}).setdefault("catalogue_features", [])
    cfg["ranker"].setdefault("fold", "")
    cfg.setdefault("catalogue", {}).setdefault("copy_columns", [])
    inst = cfg.setdefault("instrument", {})
    inst.setdefault("name", instrument.DEFAULT)
    if inst.get("response"):                       # a response file given here is relative to the configuration
        inst["response"] = str((base / inst["response"]).resolve())
    instrument.use(inst["name"], **{k.upper(): v for k, v in inst.items() if k != "name"})
    trace = cfg.setdefault("trace", {})
    if trace.get("model"):
        if trace["model"] not in trace_models.MODELS:
            raise ValueError(f"{path}: [trace] model '{trace['model']}' is not one of {sorted(trace_models.MODELS)}")
        trace["calibration"] = str((base / trace.get("calibration", "")).resolve())
        if not Path(trace["calibration"]).is_dir():
            raise ValueError(f"{path}: [trace] calibration folder {trace['calibration']} does not exist")
    streaks = cfg.setdefault("streaks", {})
    streaks.setdefault("model", "jwst_fans")
    streaks.setdefault("options", {})
    from . import streak_models                    # imported here: streak_models imports this module
    streak_models.resolve(streaks["model"])        # an unknown model stops the run now, not object by object
    cfg.setdefault("output_columns", {})
    cfg.setdefault("run", {}).setdefault("max_memory_gb", 0)       # 0: half of the memory the run may use (memory.py)
    cfg["path"] = str(path)
    return cfg


def read_table(path):
    """A Parquet, CSV or FITS/ECSV table as a DataFrame."""
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    return Table.read(path).to_pandas()


def objects(cfg, extra=()):
    """The object table indexed by id, with the pipeline's column names (COLUMNS, plus the table columns named in
    extra) and absolute file paths."""
    cols = cfg["columns"]
    t = read_table(cfg["paths"]["objects"])
    missing = [f"{k} ('{cols[k]}')" for k, v in COLUMNS.items() if v[2] and cols[k] not in t.columns]
    missing += [c for c in extra if c not in t.columns]
    if missing:
        raise ValueError(f"object table {cfg['paths']['objects']} lacks columns: {', '.join(missing)}")
    out = t[[cols[k] for k in COLUMNS] + list(extra)].copy()
    out.columns = list(COLUMNS) + list(extra)
    out["id"] = out.id.astype(np.int64)
    if out.id.duplicated().any() or (out.id < 0).any():
        raise ValueError("object ids must be unique non-negative integers (-1 means none in the outputs)")
    root = Path(cfg["paths"]["data_root"])
    for k in ("spectrum_2d", "image"):
        out[k] = [str(root / p) if isinstance(p, str) and p else "" for p in out[k]]
    out["target"] = out.target.astype(bool)
    out["matched"] = out.matched.astype(bool)
    return out.set_index("id", drop=False)


CFG, OBJ = None, None   # set in every process by setup()


def setup(path, extra=()):
    """Load the configuration and object table into this process (CFG, OBJ); a worker pool's initializer."""
    global CFG, OBJ
    CFG = load(path)
    OBJ = objects(CFG, extra)
    return CFG, OBJ
