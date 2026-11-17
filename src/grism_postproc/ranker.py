"""Optional artifact ranker: how much each candidate that passes the finder's cuts resembles the candidates of the
negated 2D that pass them (TabICL, a pretrained tabular foundation model used in context; no training, no labels).

1. Population: the candidates kept by the finder's cuts (line, not broad, no dipole, not crowded) of the 2D (label 1:
   real lines and the artifacts that pass the cuts) and of the negated 2D (label 0: artifacts that pass the cuts).
   Junk that is commoner in the 2D than in its negation (broad and crowded features) is removed by the cuts, so in
   this population the two sets differ mainly by the real lines.
2. Features: the finder's 18 measures (MEASURES); with --full also the object-table columns listed in
   [ranker].catalogue_features (identical for both labels of an object; none is fine), the row profile / S/N
   (17 values) and the candidate's S/N curve within +-40 columns minus its median, / S/N (21 values).
3. Folds: the object-table column named by [ranker].fold assigns each target a field fold. Candidates of objects with
   fold < 0 are scored by one fit whose context is every fold >= 0 (random seed 0); candidates of fold k >= 0 are
   scored out of fold, by a fit whose context is the other folds >= 0 (seed 1 + k). Without a fold column, FOLDS folds
   by field (sorted field names, fold = position modulo FOLDS) and every candidate is scored out of fold. A context
   holds every label-0 row and at most REAL_MAX label-1 rows (the first of a random permutation with the fit's seed).
4. artifact = P(label 0). Label-free threshold t_free = odds / (1 + odds), odds = label-0 / label-1 context rows: a
   candidate with artifact > t_free is more typical of the negated 2D's survivors than of the 2D's (lines.py drops it).
TabICL as in the production run (MEMBERS members, KV cache, random_state SEED, CPU). Needs torch and tabicl (optional
dependencies; the first use downloads the model weights). Writes scores.parquet (id, column, run, fold, artifact,
t_free) into a new --output-dir. Run as python -m grism_postproc.ranker.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, memory

MEASURES = ["cal", "local_sig", "scatter_cal", "row0_ratio", "abs_row_shift", "covered", "galaxy", "width_kms",
            "broad_gain", "peak_fwhm", "dip", "dip_ratio", "dip_width", "abs_dip_offset", "n_pos", "n_pos3", "n_cand",
            "cont_snr"]
MEMBERS, SEED = 4, 42     # TabICL members and random_state (as the production run)
REAL_MAX = 5000           # label-1 context rows (random subsample)
FOLDS = 4                 # field folds when the object table has no fold column


def measures(c):
    """The finder's measures of candidates c (derived columns added)."""
    return c.assign(scatter_cal=c.scatter * c.cal / c.snr, abs_row_shift=c.row_shift.abs(),
                    galaxy=c["shape"] == "galaxy", dip_ratio=c.dip / c.cal,
                    abs_dip_offset=c.dip_offset.abs())[MEASURES].astype(float)


def features(c, cat):
    """The measures, and with cat (catalogue columns by object id, possibly none) those columns and the raw
    profiles."""
    x = measures(c).to_numpy()
    if cat is None:
        return x
    snr = c.snr.to_numpy()[:, None]
    near = (np.stack(c.curve_near.to_numpy()) - c.curve_median.to_numpy()[:, None]) / snr
    return np.column_stack([x, cat.reindex(c.id).to_numpy(), np.stack(c.row_snr.to_numpy()) / snr, near])


def kept(candidates):
    """The candidates that pass the finder's cuts."""
    c = pd.read_parquet(Path(candidates) / "candidates.parquet")
    return c[c.line & ~c.broad & ~c.dipole & ~c.crowded].reset_index(drop=True)


def folds(obj, fold_col):
    """Fold of every object: the fold column, or FOLDS folds by field."""
    if fold_col:
        return obj[fold_col].astype(int)
    fields = sorted(obj.field.astype(str).unique())
    return obj.field.astype(str).map({f: i % FOLDS for i, f in enumerate(fields)})


def fit_predict(pos, neg, query, cat):
    """P(label 0) of the queries for a context of pos (label 1) and neg (label 0), and the label-free threshold."""
    import torch  # noqa: F401  (before scikit-learn, which tabicl imports)
    from tabicl import TabICLClassifier
    start = time.time()
    clf = TabICLClassifier(n_estimators=MEMBERS, kv_cache=True, device="cpu", random_state=SEED)
    clf.fit(np.vstack([features(pos, cat), features(neg, cat)]).astype(np.float32),
            np.r_[np.ones(len(pos), int), np.zeros(len(neg), int)])
    p0 = clf.predict_proba(features(query, cat).astype(np.float32))[:, 0]
    print(f"context {len(pos)} real + {len(neg)} negated survivors, {len(query)} queries, {time.time() - start:.0f} s",
          flush=True)
    odds = len(neg) / len(pos)
    return p0, odds / (1 + odds)


def rank(cfg_path, real, negated, full=False):
    """Scores (DataFrame) of every candidate of both runs that passes the cuts."""
    cfg = config.load(cfg_path)
    fold_col, cat_cols = cfg["ranker"]["fold"], list(cfg["ranker"]["catalogue_features"])
    obj = config.objects(cfg, ([fold_col] if fold_col else []) + cat_cols)
    fold = folds(obj, fold_col)
    sets = {run: kept(path) for run, path in (("real", real), ("negated", negated))}
    for c in sets.values():
        c["fold"] = fold.reindex(c.id).to_numpy()
    cat = obj[cat_cols] if full else None
    out = []
    for k in ([-1] if (fold < 0).any() else []) + sorted(fold[fold >= 0].unique()):
        ctx = {run: c[(c.fold >= 0) & (c.fold != k)] for run, c in sets.items()}
        pos = ctx["real"].iloc[np.random.default_rng(1 + k).permutation(len(ctx["real"]))[:REAL_MAX]]
        q = pd.concat([c[(c.fold < 0) if k < 0 else (c.fold == k)].assign(run=run) for run, c in sets.items()],
                      ignore_index=True)
        if len(q):
            q["artifact"], q["t_free"] = fit_predict(pos, ctx["negated"], q, cat)
            out.append(q[["id", "column", "run", "fold", "artifact", "t_free"]])
    return pd.concat(out, ignore_index=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--real", type=Path, required=True, help="finder.py output folder of the 2D")
    ap.add_argument("--negated", type=Path, required=True, help="finder.py --negate output folder")
    ap.add_argument("--full", action="store_true", help="add the catalogue features and the raw profiles")
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.output_dir.exists():
        print(f"refusing to overwrite {a.output_dir}", file=sys.stderr)
        return 1
    memory.guard(config.load(a.config)["run"]["max_memory_gb"])
    out = rank(a.config, a.real, a.negated, a.full)
    a.output_dir.mkdir(parents=True)
    out.to_parquet(a.output_dir / "scores.parquet", index=False)
    print(f"{len(out)} scores; flagged (artifact > t_free): "
          f"{out[out.artifact > out.t_free].groupby('run').size().to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
