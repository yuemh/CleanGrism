#!/usr/bin/env python3
"""Object table of the EIGER / ASPIRE handoffs in the form grism_postproc reads (an example adapter).

1. Every catalogued object of the all-object handoff (eiger_aspire_229495_full_handoff_v1/objects.parquet): id
   (object_row), field (group_id), survey (dataset), position and the paths of its 2D spectrum and image cutout,
   relative to that handoff (use it as [paths].data_root).
2. The detection-band (F356W) columns of its catalogue (catalogs/objects.parquet, one row per object in the same
   order): magnitude, mosaic position, local background, segment bounding box and match flag.
3. target: the objects of the line-search sample (eiger_aspire_26476_full_handoff_v1/objects.parquet).
4. With --ranker-features, the 40 catalogue features of that sample's frozen baseline table (analysis/
   load_dataset.py of the sample handoff, without its morph2d columns), the extra ranker inputs of the production run.
5. With --splits (the production field split, runs/reference_v1/reference_logits.parquet: object_row, split,
   fold_id), ranker_fold = the field fold of the training fields (0-3) and -1 for the dev and test fields (scored
   only, never used as ranker context), and noise_pool = the training-field targets, without the objects listed in
   --noise-exclude (a CSV with column object_row; production excluded the known emitters with a redshift).
Writes objects.parquet into a new --output-dir.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
CATALOGUE = ["F356W_kron_mag_ab", "F356W_x", "F356W_y", "F356W_local_background", "F356W_bbox_xmin",
             "F356W_bbox_xmax", "F356W_bbox_ymin", "F356W_bbox_ymax", "F356W_matched"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all-objects", type=Path, required=True, help="eiger_aspire_229495_full_handoff_v1")
    ap.add_argument("--sample", type=Path, required=True, help="eiger_aspire_26476_full_handoff_v1")
    ap.add_argument("--ranker-features", action="store_true", help="add the sample's 40 baseline features")
    ap.add_argument("--splits", type=Path, help="reference_logits.parquet: add ranker_fold and noise_pool")
    ap.add_argument("--noise-exclude", type=Path, help="CSV with column object_row: left out of noise_pool")
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()
    if a.output_dir.exists():
        print(f"refusing to overwrite {a.output_dir}", file=sys.stderr)
        return 1
    o = pd.read_parquet(a.all_objects / "objects.parquet", columns=["object_row", "group_id", "dataset", "ra", "dec",
                                                                     "spectrum_2d_path", "image_3band_path"])
    cat = pd.read_parquet(a.all_objects / "catalogs/objects.parquet", columns=CATALOGUE)
    if len(cat) != len(o) or not np.array_equal(o.object_row.to_numpy(), np.arange(len(o))):
        raise ValueError("the catalogue and the object list are not in the same row order")
    o = pd.concat([o, cat], axis=1)
    sample = pd.read_parquet(a.sample / "objects.parquet", columns=["original_full_row"]).original_full_row
    o["target"] = o.object_row.isin(sample)
    if a.ranker_features:
        sys.path.insert(0, str(a.sample / "analysis"))
        from load_dataset import load_dataset
        d = load_dataset()
        keep = [i for i, n in enumerate(d["feature_names"]) if not str(n).startswith("morph2d")]
        X = pd.DataFrame(d["X"][:, keep], columns=[str(d["feature_names"][i]) for i in keep],
                         index=d["objects"].original_full_row.to_numpy())
        o = o.join(X, on="object_row")
    if a.splits:
        fold = pd.read_parquet(a.splits, columns=["object_row", "fold_id"]).set_index("object_row").fold_id
        o["ranker_fold"] = fold.reindex(o.object_row).fillna(-1).astype(int).to_numpy()
        out = set(pd.read_csv(a.noise_exclude).object_row) if a.noise_exclude else set()
        o["noise_pool"] = o.target & (o.ranker_fold >= 0) & ~o.object_row.isin(out)
    a.output_dir.mkdir(parents=True)
    o.to_parquet(a.output_dir / "objects.parquet", index=False)
    print(f"{len(o)} objects, {int(o.target.sum())} targets, {o.shape[1]} columns")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
