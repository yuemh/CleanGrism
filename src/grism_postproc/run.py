"""The whole pipeline, stage after stage, into one output folder (one subfolder per stage).

1. clean: the cleaned 2D of every target (decision maps, used for each line's cleaning decision and neighbour).
2. calibration: noise samples of the line finder's S/N curves.
3. finder: line candidates in each target's LINE2D (the 2D before cleaning, as the catalogue was built).
4. With --ranker: finder_negated (the same search in the negated LINE2D) and ranker (TabICL artifact scores; needs
   torch and tabicl in this environment). Without it no candidate is dropped as an artifact by the ranker.
5. lines: the line list (cuts, ranker, equivalent width, forced line-set fits, the cleaning decision at each line).
6. identity, ownership, vetoes, redshift, catalogue: same photons, owners, artifact vetoes, one redshift per object and
   the final tables (catalogue/).
Each stage is also a command of its own (python -m grism_postproc.<stage> --help) and refuses to overwrite its
folder. run.py lists the finished stages in finished.txt; with --resume it skips them (remove the folder of a stage
that stopped half way first).
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

from . import (calibrate, catalogue, clean, config, finder, identity, lines, memory, ownership, ranker, redshift,
               vetoes)


def stages(cfg, out, workers, ids, use_ranker):
    """[(name, main function, arguments)] of the pipeline in order."""
    c, w = ["--config", cfg], ["--workers", str(workers)]
    sel = ["--ids", str(ids)] if ids else []
    steps = [("clean", clean.main, c + sel + w),
             ("calibration", calibrate.main, c + w),
             ("finder", finder.main, c + ["--calibration", str(out / "calibration")] + sel + w)]
    if use_ranker:
        steps += [("finder_negated", finder.main, c + ["--calibration", str(out / "calibration"), "--negate"] + sel
                   + w),
                  ("ranker", ranker.main, c + ["--real", str(out / "finder"), "--negated", str(out / "finder_negated"),
                                               "--full"])]
    scores = ["--scores", str(out / "ranker")] if use_ranker else []
    steps += [("lines", lines.main, c + ["--candidates", str(out / "finder"), "--clean", str(out / "clean")] + scores
               + w),
              ("identity", identity.main, c + ["--lines", str(out / "lines/lines.parquet"), "--candidates",
                                               str(out / "finder/candidates.parquet")] + w),
              ("ownership", ownership.main, c + ["--lines", str(out / "lines/lines.parquet"), "--pairs",
                                                 str(out / "identity/pairs.parquet"), "--clean", str(out / "clean")]
               + w),
              ("vetoes", vetoes.main, c + ["--lines", str(out / "ownership/lines.parquet"), "--clean",
                                           str(out / "clean")] + w),
              ("redshift", redshift.main, c + ["--lines", str(out / "vetoes/lines.parquet")]),
              ("catalogue", catalogue.main, c + ["--vetoes", str(out / "vetoes"), "--redshift", str(out / "redshift")])]
    return [(name, fn, args + ["--output-dir", str(out / name)]) for name, fn, args in steps]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--ids", type=Path, help="CSV with column id: only these targets (a test run; their lines are "
                    "linked only with lines of targets in the list)")
    ap.add_argument("--ranker", action="store_true", help="run the TabICL artifact ranker (needs torch and tabicl)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", action="store_true", help="skip stages already finished in --output-dir")
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.output_dir.exists() and not a.resume:
        print(f"refusing to overwrite {a.output_dir} (use --resume to continue a run)", file=sys.stderr)
        return 1
    if a.ranker and importlib.util.find_spec("tabicl") is None:
        print("--ranker needs torch and tabicl in this environment (pip install .[ranker])", file=sys.stderr)
        return 1
    cfg = config.load(a.config)                                      # fail early on a bad configuration or table
    memory.guard(cfg["run"]["max_memory_gb"])
    optional = [cfg.get("calibrate", {}).get("pool", ""), cfg["ranker"]["fold"]]
    config.objects(cfg, [c for c in optional if c] + cfg["ranker"]["catalogue_features"]
                   + cfg["catalogue"]["copy_columns"])
    a.output_dir.mkdir(parents=True, exist_ok=True)
    finished = a.output_dir / "finished.txt"
    done = set(finished.read_text().split()) if finished.exists() else set()
    for name, fn, args in stages(str(a.config.resolve()), a.output_dir, a.workers, a.ids, a.ranker):
        if name in done:
            print(f"[{name}] finished earlier, skipped")
            continue
        start = time.time()
        print(f"[{name}] python -m grism_postproc.{fn.__module__.split('.')[-1]} {' '.join(args)}", flush=True)
        if fn(args) != 0:
            print(f"[{name}] failed", file=sys.stderr)
            return 1
        with open(finished, "a") as f:
            f.write(f"{name}\n")
        print(f"[{name}] done in {time.time() - start:.0f} s", flush=True)
    print(f"catalogue: {a.output_dir / 'catalogue'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
