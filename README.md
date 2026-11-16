# grism_postproc

Post-processing of slitless (NIRCam WFSS) 2D grism spectra, from the extracted 2D spectra, image cutouts and an
object catalogue to a line catalogue. Every emission line gets an owner, a rest-frame identity and artifact
vetoes, and every object gets one class and redshift from all its lines.

The pipeline has these stages:

1. **Cleaning** (`clean`). Light in each target's 2D spectrum that is not the target's own is removed: streaks from
   bright stars, neighbours' emission lines modelled with each neighbour's own detection-band (F356W) image, leftover
   continuum bands and a smooth background surface. The models come only from the images, never from the grism
   data. The cleaning's decision map says, for every feature, whether its light was kept or given to a neighbour.
2. **Line finding** (`calibrate`, `finder`, optional `ranker`, `lines`). Each target's 2D spectrum is scanned with its
   own line image (its detection-band light), and the candidates are tested against noise, wiggles, continuum bands,
   data edges and neighbours' lines. The formal S/N is calibrated on random columns of real spectra. An optional
   TabICL ranker compares the survivors with those of the negated 2D spectra. Each selected line gets forced fits of
   the [O III] doublet, H-beta and the He I / Pa-gamma pair.
3. **Ownership and deblending** (`identity`, `ownership`). A bright line of one object also appears in its
   neighbours' 2D spectra. Two lines are the same photons only when their throughput-corrected fluxes are identical
   and the other 2D detects the line at the predicted column. Such lines form one physical line. Its claimants are
   then fitted with their own line images in each other's 2D spectra, which gives a primary owner. A line that
   several objects' 2D spectra hold is reported as ambiguous, with that primary owner.
4. **Artifact removal** (`vetoes`). Unresolved hot pixels and lines where a bright continuum starts or ends are
   vetoed; lines near the data edge and streak-like lines are flagged.
5. **Redshifts and the final catalogue** (`redshift`, `catalogue`). Each object gets one redshift that explains its
   lines, from a 21-line list with fixed physical vetoes and a chance control. An object with one line gets the
   single-line policy. The tables are written as Parquet, CSV and FITS.

`python -m grism_postproc.run` runs every stage into one output folder. Each stage is also a command of its own.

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

The grid of the 2D spectra (31 x 901 pixels, trace on row 15, 10 A per column from 3.1005 um) and the pixel scales
are constants in `src/grism_postproc/instrument.py`.

## Run

```bash
cp config/example.toml my.toml                      # edit the paths and column names
python -m grism_postproc.run --config my.toml --workers 8 --output-dir runs/first
python -m grism_postproc.run --config my.toml --workers 8 --ranker --output-dir runs/with_ranker  # as production
```

Every command refuses to overwrite an existing output folder. `--resume` continues a run after its last finished
stage. `--ids ids.csv` (a CSV with column `id`) restricts the run to some targets for a test; lines are then linked
only between targets in the list. The final tables are in `runs/first/catalogue/`. Its `README.md` describes every
column; [docs/outputs.md](docs/outputs.md) gives the same descriptions.

[docs/pipeline.md](docs/pipeline.md) describes each stage: its method, command, inputs, outputs and running time.
The module docstrings give each method as numbered steps, with its constants at the top of the module.

## Validation and limitations

[docs/validation.md](docs/validation.md) summarises the checks. Run from the raw inputs on the EIGER and ASPIRE data
(26,476 targets, 37 minutes with 14 workers), the package reproduces the research pipeline's catalogue exactly, stage
by stage. The rules were chosen on development fields with known [O III] emitters and blind visual checks, and the
test fields were scored once.
Known limitations:

- The reference labels are not truth: [O III] 5008 is very likely real, the 4959 line may be undetected, and some
  objects are single-line emitters.
- Most lines that several objects' 2D spectra hold cannot be assigned from the data. They are reported as ambiguous
  with a primary owner, not forced to one owner.
- Neighbours far along the dispersion are placed on the catalogue row offset, which can be wrong by 1-3 rows (trace
  curvature). This was not corrected.
- The artifact vetoes remove only clear artifacts; a blind check judged about 28% of the kept lines on development
  fields to be junk (residuals of bright continua, weak features).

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
                      scene.py (neighbours, stamps), streaks.py, bands.py, clean.py, calibrate.py, finder.py,
                      ranker.py, lines.py, identity.py, ownership.py, vetoes.py, redshift.py, catalogue.py, run.py
config/example.toml   configuration template
docs/                 inputs, pipeline, outputs, validation
examples/eiger_aspire object-table adapter and configuration of the production run
tests/                unit tests and a synthetic end-to-end run (pytest)
AGENTS.md             short instructions for coding agents
```
