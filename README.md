# grism_postproc

Turns NIRCam WFSS 2D grism spectra, image cutouts and an object catalogue into a catalogue of emission lines and
redshifts. Each line gets an owner (or is marked ambiguous), a rest-frame identity and artifact vetoes; each object
gets one class and redshift from all its lines.

**Start with [docs/postprocessing.md](docs/postprocessing.md):** it explains every step with its rules and thresholds.

| Step | What it does | Command (`python -m grism_postproc.…`) |
|---|---|---|
| 1 | removes the light of other sources from each 2D spectrum | `clean` |
| 2 | finds line candidates and tests them | `calibrate`, `finder` |
| 3 | selects the real lines and fits the [O III] and He I partners | `ranker` (optional), `lines` |
| 4 | matches lines of two objects that are the same photons | `identity` |
| 5 | decides which object each line belongs to | `ownership` |
| 6 | vetoes artifacts | `vetoes` |
| 7 | gives each object one redshift | `redshift` |
| 8 | writes the line and object tables | `catalogue` |

`python -m grism_postproc.run` runs all steps into one output folder.

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e .                 # numpy, scipy, pandas, pyarrow, astropy, scikit-image
pip install -e ".[ranker]"       # optional: torch and tabicl, only for the artifact ranker
pip install -e ".[test]"         # pytest
```

Python 3.11 or later. Tested with Python 3.14, numpy 2.4, scipy 1.17, pandas 3.0 and 2.3, astropy 7.2,
scikit-image 0.26, pyarrow 23, torch 2.11 and tabicl 2.2.

## Inputs

The pipeline reads three kinds of input, described in [docs/inputs.md](docs/inputs.md):

- **An object table** with one row per catalogued object of each field: the targets to process and every other
  object whose light can reach their spectra. It needs an id, field, position, detection-band magnitude, mosaic
  position, local background and segment bounding box, and the paths of each object's 2D spectrum and image cutout.
  The `[columns]` section of the configuration maps these to your column names, so a catalogue made by another
  builder works without renaming.
- **2D spectra**: one FITS file per object with the extensions `SPEC2D`, `LINE2D` (continuum-subtracted), `WHT2D`
  (inverse variance) and `STATS` (one row per exposure).
- **Image cutouts**: one FITS file per object with the detection band (`F356W`) and its WCS.

The grid of the 2D spectra (31 × 901 pixels, trace on row 15, 10 Å per column from 3.1005 µm) and the pixel scales
are constants in `src/grism_postproc/instrument.py`. Optionally, a trace model (`[trace]`; one function per instrument
in `trace_models.py`) places neighbours along curved spectral traces in the cleaning, identity and ownership steps.

## Run

```bash
cp config/example.toml my.toml                      # edit the paths and column names
python -m grism_postproc.run --config my.toml --workers 8 --output-dir runs/first
python -m grism_postproc.run --config my.toml --workers 8 --ranker --output-dir runs/with_ranker  # as production
```

Every command refuses to overwrite an existing output folder. It also stops itself with exit code 3, killing its
workers, if the run uses more memory than `[run] max_memory_gb` (default: half of the memory it may use) or less than
10% of that memory is free (`memory.py`). The memory a run may use is the machine's memory, or the limit of its
container or batch job (Linux control groups, as set by Docker or Slurm). The guard works on Linux and macOS; on
other systems it says once that the run is not guarded. `--resume` continues a run after its last finished
stage. `--ids ids.csv` (a CSV with column `id`) restricts the run to some targets for a test; lines are then linked
only between targets in the list. The final tables are in `runs/first/catalogue/`. Its `README.md` describes every
column; [docs/outputs.md](docs/outputs.md) gives the same descriptions.

## Validation and limitations

Run from the raw inputs on the EIGER and ASPIRE data (26,476 targets; 37 minutes with 14 workers), version 0.1
reproduced the research pipeline's catalogue exactly, step by step; version 0.2 adds one rule, the [O III] copy test,
which changes the class of 82 objects; version 0.3 places neighbours along curved traces when a trace model is
configured (as for EIGER and ASPIRE), which changes the class of 653 objects; version 0.4 adds the flux-loss flag
(lines above S/N 10 whose light the cleaning mostly removed; a flag only, no change of status or class)
([docs/validation.md](docs/validation.md)).
The rules were chosen on development fields with known [O III] emitters and blind visual checks; the test fields were
scored once. Section 14 of [docs/postprocessing.md](docs/postprocessing.md) lists the limitations. The two most
important are that most lines shared by several objects' 2D spectra cannot be assigned from the data (they are reported
as ambiguous), and that some kept lines are junk: an early blind check judged about 28% of the kept development lines
junk, counting weak features; a later one of 300 version-0.3 lines judged 4.3% clearly junk and 11% unsure, mostly
faint lines at calibrated S/N 5-6.

## Repository and data

This repository holds code, configuration and documentation only. Data, 2D spectra, images, intermediate tables and
catalogues stay outside it (`.gitignore` excludes FITS, Parquet, NumPy and run folders). The only data file is
`src/grism_postproc/data/grismr_response.csv` (92 kB): the F356W GRISMR relative response of NIRCam modules A and B
from the JWST CRDS photom references `jwst_nircam_photom_0165.fits` (A) and `jwst_nircam_photom_0164.fits` (B).
`examples/eiger_aspire/` builds the object table of the EIGER and ASPIRE data handoff and holds its production
configuration.

## Development

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -q   # unit tests and a synthetic end-to-end run
```

The code follows a few rules. Each module's docstring describes its method as numbered steps in plain sentences, and
its constants sit in one commented block at the top. Every command writes into a new output folder, and a stage that
processes objects one by one records a failing object in `errors.csv` and carries on. A change to a rule must be
checked against a reference run before it is adopted (docs/validation.md). Lines are at most 120 characters.

## Layout

```
src/grism_postproc/   instrument.py (grid constants), config.py (configuration, object table), images.py,
                      scene.py (neighbours, stamps), streaks.py, streak_models.py, bands.py, clean.py,
                      calibrate.py, finder.py, ranker.py, lines.py, identity.py, ownership.py, vetoes.py,
                      redshift.py, catalogue.py, run.py
config/example.toml   configuration template
docs/                 postprocessing (the method), inputs, outputs, validation
examples/eiger_aspire object-table adapter and configuration of the production run
tests/                unit tests and a synthetic end-to-end run (pytest)
AGENTS.md             short instructions for coding agents
```
