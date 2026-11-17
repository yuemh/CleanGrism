"""Noise calibration of the line finder: samples of its formal S/N curves at random columns of random targets.

1. Objects: NULL_OBJECTS targets drawn at random (seed SEED) from the noise pool: every target with a 2D spectrum, or
   only those flagged in the object-table column named by [calibrate].pool (for example the training fields without
   known emitters, so that real lines do not inflate the scatter).
2. Samples: the finder's single-line S/N curves of each (two shapes, three widths; finder.curves) every EVERY columns
   (beyond the S/N curve's correlation length), with the object's survey.
The finder divides each formal S/N by the robust scatter (1.4826 x median absolute deviation) of these samples of
its survey, shape and width: WHT2D understates the noise, so the formal S/N is about 1.2-1.8 times too high.
Writes noise.parquet (id, survey, shape, fwhm_kms, column, snr) and errors.csv into a new --output-dir.
Run as python -m grism_postproc.calibrate.
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, finder, images, memory

NULL_OBJECTS = 2000       # targets sampled for the noise scale
EVERY = 15                # columns between noise samples (beyond the S/N curve's correlation length)
SEED = 0                  # random choice of the noise objects


def object_noise(t):
    """Noise samples of one object's S/N curves (none without a line image), or (id, error) when it fails."""
    try:
        r = config.OBJ.loc[t]
        _, L, W, _, modules = images.spectrum(r.spectrum_2d)
        data, hdr = images.image(r.image)
        try:
            M = images.line_image(r, data, hdr)
        except ValueError:
            return []
        per = finder.curves(L, W, M, float(np.mean(modules == "B")))[0]
        cols = np.arange(L.shape[1])
        return [dict(id=t, survey=r.survey, shape=shape, fwhm_kms=fwhm, column=int(x), snr=float(curve[x]))
                for shape, fwhm, _, _, curve, _ in per for x in cols[::EVERY]]
    except Exception as e:                                            # noqa: BLE001 (one object; recorded)
        return (t, f"{type(e).__name__}: {e}")


def calibrate(cfg_path, workers=8):
    """Noise samples (DataFrame) and per-object errors (DataFrame)."""
    cfg = config.load(cfg_path)
    pool_col = cfg.get("calibrate", {}).get("pool", "")
    obj = config.objects(cfg, [pool_col] if pool_col else [])
    pool = obj[obj.target & (obj.spectrum_2d != "")].sort_index()
    if pool_col:
        pool = pool[pool[pool_col].astype(bool)]
    ids = pool.sample(min(NULL_OBJECTS, len(pool)), random_state=SEED).index.tolist()
    rows, errors = [], []
    with Pool(workers, initializer=config.setup, initargs=(cfg_path,)) as p:
        for res in p.imap(object_noise, ids, chunksize=8):
            (errors.append(res) if isinstance(res, tuple) else rows.extend(res))
    return pd.DataFrame(rows), pd.DataFrame(errors, columns=["id", "error"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.output_dir.exists():
        print(f"refusing to overwrite {a.output_dir}", file=sys.stderr)
        return 1
    memory.guard(config.load(a.config)["run"]["max_memory_gb"])
    out, errors = calibrate(a.config, a.workers)
    a.output_dir.mkdir(parents=True)
    out.to_parquet(a.output_dir / "noise.parquet", index=False)
    errors.to_csv(a.output_dir / "errors.csv", index=False)
    print(f"{out.id.nunique()} objects, {len(out)} noise samples; {len(errors)} errors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
