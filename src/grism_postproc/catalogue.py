"""Final catalogue: every line with its owner, identity, vetoes and flags, and every object with lines with its class
and redshift.

1. Lines: the lines of vetoes.py (the line list with ownership, measures and vetoes) with the identity and class of the
   final redshift solution (redshift.py on those lines), and the object's survey, field and position from the object
   table.
2. Objects: every object with at least one line: its redshift solution (class none when it primarily owns no line
   that survives the vetoes), its line counts per status, survey, field and position, and the object-table columns
   listed in [catalogue].copy_columns (copied unchanged, never used; for example reference labels).
3. Column names: the object id, survey, field, ra and dec columns take their names in the object table ([columns]);
   any column can be renamed with [output_columns] (pipeline name = output name).
Writes lines and objects as Parquet, CSV and FITS, and README.md (counts and column descriptions), into a new
--output-dir. Run as python -m grism_postproc.catalogue.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

from . import config, memory

LINE_COLS = {
    "line_id": "line identifier: id x 10 + rank",
    "id": "object whose 2D spectrum holds the line",
    "rank": "rank of the line within its object by calibrated S/N (1 = brightest)",
    "survey": "survey of the object", "field": "field of the object", "ra": "object RA (deg)",
    "dec": "object Dec (deg)",
    "column": "2D column of the line (fractional; refined centre)", "finder_column": "column found by the finder",
    "wavelength_a": "observed wavelength (A)", "cal_snr": "calibrated S/N of the line in this 2D",
    "local_sig": "S/N over the local scatter of the finder's S/N curve",
    "width_kms": "fitted velocity FWHM (km/s)", "ew_obs_a": "observed equivalent width (A; NaN on a continuum <= 0)",
    "artifact_score": "ranker artifact score (NaN without the ranker)",
    "cleaning_decision": "the cleaning's decision at the line (own, neighbour, ambiguous, blended, unexplained, "
                         "continuum_leftover)",
    "z_if_o3": "redshift if the line is [O III] 5008", "s5008": "forced-fit S/N of [O III] 5008 at the line",
    "s4960": "forced-fit S/N of [O III] 4960 predicted by it", "shb": "forced-fit S/N of H-beta predicted by it",
    "ratio_4960_5008": "forced-fit 4960 / 5008 amplitude ratio",
    "s_pag": "forced-fit S/N of Pa-gamma if the line is He I 10833",
    "o3_testable": "the window of the 4960 line it predicts as [O III] 5008 lies on valid data (copy test possible)",
    "o3_mismatch": "copy test: significance (sigma) of the 4960 window's difference from a scaled copy of this line",
    "o3_unexplained": "copy test: share of the 4960 window's signal that a scaled copy of this line does not explain",
    "o3_consistent": "the line can be [O III] 5008: testable, 4960 not brighter, and not (mismatch >= 8 and "
                     "unexplained >= 0.85)",
    "pline": "physical line: lines of different objects with the same pline are the same photons",
    "system": "line_id of the brightest line of the line's [O III]+H-beta or He I+Pa-gamma system (else its own)",
    "status": "own (only this object's 2D holds it), ambiguous (several objects' 2D spectra hold it), neighbour "
              "(the cleaning gave it to a neighbour) or vetoed (artifact)",
    "primary": "primary owner (object id): the best-fitting claimant for an ambiguous line, the object itself for an "
               "own line, the cleaning's main neighbour for a neighbour's line (-1 when unknown)",
    "margin": "primary owner's mean chi-square advantage per 2D over the closest rival (ambiguous lines)",
    "n_claimants": "objects whose 2D spectra hold the physical line", "claimants": "their ids (;-separated)",
    "identity": "rest-frame line in the redshift solution of the object that classifies it (e.g. O3_5008)",
    "line_class": "class of that solution (none when the line is in no object's solution)",
    "veto": "veto names (pixel, boundary; ;-separated)",
    "flag_edge": "within 20 columns of the data end (flag only)",
    "flag_streak": "most of its light outside the object's light rows (flag only)",
    "flag_flux_loss": "calibrated S/N above 10 and less than half of its LINE2D light left in the cleaned 2D (flag "
                      "only)",
    "d_edge": "columns to the nearest end of the valid trace data",
    "streak": "share of the positive flux in columns +-1 outside the object's light rows",
    "jump": "relative change of the continuum S/N across the line",
    "pixel": "share of the positive S/N^2 within 7 x 7 pixels held by the two largest pixels",
    "survival": "share of the line's LINE2D light left in the cleaned 2D (profile-weighted, 3 columns; 0 without "
                "positive LINE2D light there)"}
OBJECT_COLS = {
    "id": "object", "best_class": "O3+Hb, O3-compatible single, Ha, HeI+Pag, SIII, Pab, Paa, single, or none (no "
                                  "line it primarily owns)",
    "z": "redshift of the class (NaN for single and none)", "n_explained": "lines explained by the redshift",
    "n_forced": "doublet partners detected by forced fits (counted in n_explained)",
    "explained": "rest-frame lines explained (;-separated)",
    "alt_class": "another family explaining the same lines (degenerate solution)",
    "class_line_wavelength_a": "observed wavelength of the brightest explained line (A)",
    "class_ambiguous": "the class rests on a line that several objects' 2D spectra share",
    "bright": "detection band brighter than 22.5 mag with an O3 or H-alpha class (a warning)",
    "n_lines": "lines in the object's 2D", "n_own": "of them own", "n_ambiguous": "ambiguous",
    "n_neighbour": "a neighbour's", "n_vetoed": "vetoed",
    "survey": "survey", "field": "field", "ra": "RA (deg)", "dec": "Dec (deg)"}


def catalogue(lines, z_objects, z_lines, obj, copy_columns=()):
    """(lines, objects) of the final catalogue, with pipeline column names (steps 1-2)."""
    L = lines.drop(columns=["line_class"]).merge(z_lines[["line_id", "identity", "line_class"]], on="line_id",
                                                 how="left").rename(columns={"ownership": "cleaning_decision"})
    L["line_class"] = L.line_class.fillna("none")
    for c in ("survey", "field", "ra", "dec"):
        L[c] = obj[c].reindex(L.id).to_numpy()
    L = L[list(LINE_COLS)]
    n = L.pivot_table(index="id", columns="status", values="line_id", aggfunc="count", fill_value=0)
    n = n.reindex(columns=["own", "ambiguous", "neighbour", "vetoed"], fill_value=0).add_prefix("n_")
    n["n_lines"] = n.sum(axis=1)
    O = n.reset_index().merge(z_objects.rename(columns={"ambiguous": "class_ambiguous"}), on="id", how="left")
    O["best_class"] = O.best_class.fillna("none")
    O[["class_ambiguous", "bright"]] = O[["class_ambiguous", "bright"]].fillna(False).astype(bool)
    for c in ("survey", "field", "ra", "dec", *copy_columns):
        O[c] = obj[c].reindex(O.id).to_numpy()
    return L, O[list(OBJECT_COLS) + list(copy_columns)]


def write(L, O, cfg, out):
    """Write the tables with output column names (step 3) as Parquet, CSV and FITS, and README.md into out."""
    names = {k: cfg["columns"][k] for k in ("id", "survey", "field", "ra", "dec")} | cfg["output_columns"]
    out.mkdir(parents=True)
    for name, t in (("lines", L), ("objects", O)):
        t = t.rename(columns=names)
        t.to_parquet(out / f"{name}.parquet", index=False)
        t.to_csv(out / f"{name}.csv", index=False, float_format="%.10g")
        text = [c for c in t.columns if t[c].dtype.kind not in "biuf"]
        Table.from_pandas(t.assign(**{c: t[c].fillna("").astype(str) for c in text})).write(out / f"{name}.fits")
    text = ["# Line catalogue", "", f"{len(L)} lines ({L.status.value_counts().to_dict()}); {len(O)} objects "
            f"({O.best_class.value_counts().to_dict()}).", "", "Written by grism_postproc.catalogue; see the "
            "package's docs/postprocessing.md for the method.", "", "## lines", ""]
    text += [f"- `{names.get(k, k)}`: {v}" for k, v in LINE_COLS.items()] + ["", "## objects", ""]
    text += [f"- `{names.get(k, k)}`: {v}" for k, v in OBJECT_COLS.items()]
    text += [f"- `{names.get(k, k)}`: copied from the object table" for k in O.columns if k not in OBJECT_COLS]
    (out / "README.md").write_text("\n".join(text) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--vetoes", type=Path, required=True, help="vetoes.py output folder")
    ap.add_argument("--redshift", type=Path, required=True, help="redshift.py output folder on those lines")
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.output_dir.exists():
        print(f"refusing to overwrite {a.output_dir}", file=sys.stderr)
        return 1
    memory.guard(config.load(a.config)["run"]["max_memory_gb"])
    cfg = config.load(a.config)
    copy = list(cfg["catalogue"]["copy_columns"])
    _, obj = config.setup(a.config, extra=copy)
    L, O = catalogue(pd.read_parquet(a.vetoes / "lines.parquet"), pd.read_parquet(a.redshift / "objects.parquet"),
                     pd.read_parquet(a.redshift / "lines.parquet"), obj, copy)
    write(L, O, cfg, a.output_dir)
    print(f"{len(L)} lines {L.status.value_counts().to_dict()}; {len(O)} objects "
          f"{O.best_class.value_counts().to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
