# Pipeline

`python -m grism_postproc.run --config CFG [--ranker] [--workers N] [--ids CSV] [--resume] --output-dir OUT` runs the
stages below in order, each into its own subfolder of `OUT`. Every stage is also a command
(`python -m grism_postproc.<stage> --help`) with explicit inputs and a new output folder; no command overwrites an
existing folder. Each module's docstring gives its method as numbered steps, with its constants at the top of the
module. This page says what each stage does, what it reads and writes, and how the stages connect.

```
object table, 2D spectra, image cutouts
 ├─ clean ─────────────────────────────────── cleaned 2D, decision maps, features
 ├─ calibrate ─ finder (LINE2D) ───────────── candidates
 │              finder --negate ─ ranker ───── artifact scores (optional, --ranker)
 ├─ lines ─────────────────────────────────── line list (cuts, ranker, EW, forced fits, cleaning decision)
 ├─ identity ──────────────────────────────── same-photon pairs between objects' 2D spectra
 ├─ ownership ─────────────────────────────── physical lines, primary owners, status
 ├─ vetoes ────────────────────────────────── artifact vetoes and flags
 ├─ redshift ──────────────────────────────── one class and redshift per object
 └─ catalogue ─────────────────────────────── lines and objects (Parquet, CSV, FITS, README.md)
```

Terms used throughout:

- **2D** (2D spectrum): an object's 31 x 901 grism image with its own trace on row 15. `LINE2D` is the 2D after
  continuum subtraction, the image every stage searches and fits.
- **Line image**: the shape an emission line of an object takes in a 2D: its detection-band (F356W) light drawn on
  the 2D grid, mirrored left-right for module-B exposures, which disperse the other way.
- **Neighbour**: another catalogued object of the same field whose light reaches the target's 2D. A neighbour's line
  appears in the target's 2D shifted along the dispersion by their offset `dx` (module-A copy at `+dx`, mirrored
  module-B copy at `-dx`) and across it by `dy` rows.
- **Calibrated S/N** (`cal_snr`): the finder's formal S/N divided by the scatter of the same S/N measured at random
  columns of real spectra. The weights understate the noise, so the formal S/N is 1.2-1.8 times too high.

## 1. clean

Removes from each target's `LINE2D` the light that is not the target's, using only the detection-band images:
(0) streaks of bright stars (`streaks.py`); (1) features of the smoothed S/N map; (2) each line feature fitted with the
target's and its neighbours' line images (width, shear, row and column shifts); (3) a decision per feature (subtract,
target, blended, ambiguous, unmodelled, untouched); (4) leftover continuum bands of the neighbours' continuum
subtraction (`bands.py`); (5) a smooth 2D spline surface off the target's rows. The weights are unchanged and
nothing is masked.

- Reads: the object table, 2D spectra and image cutouts of the targets and their neighbours (brighter than 26.5 mag).
- Writes: `objects/<id>_clean.npz` (`decision` map, int8, codes in `clean.DECISIONS`; `clean`, `model` (subtracted
  line images) and `streaks` (float32; with `--full` also `band` and `surface`)), `features.parquet` (one row per
  feature: decision, fit chi-squares, main neighbour `best_N`), `bands.parquet`, `streaks.parquet`, `errors.csv`.
- The catalogue uses the decision maps (each line's `cleaning_decision`; a line the cleaning subtracted is a
  neighbour's) and the features (the main neighbour of such a line). The finder searches `LINE2D`, as the production
  catalogue did; `finder --source OUT/clean` searches the cleaned 2D instead, which has not been validated.

## 2. calibrate

Samples the finder's formal S/N curves every 15 columns of 2,000 random targets of the noise pool
(`[calibrate].pool`, default every target). Writes `noise.parquet` (id, survey, shape, width, column, S/N).

## 3. finder

Scans each target's `LINE2D` with its own line image (two shapes: the galaxy's light, and the same light summed into
one column; three velocity widths) and records candidates: local maxima of the weighted least-squares S/N above 3.
Tests: local structure in the sidebands (`local_sig`), the trace (a neighbour's line prefers other rows), coverage
of the data, width (broad bands), dipoles (wiggles and band edges) and crowding. `line` marks a real line of the
target: calibrated S/N > 5, `local_sig` > 4, on the trace and covered. Writes `candidates.parquet` and `errors.csv`.
With `--negate` the same search runs on `-LINE2D` (a null where every candidate is junk), for the ranker.

## 4. ranker (optional)

TabICL, a pretrained tabular model used in context (no training, no labels): each candidate that passes the cuts is
compared with the cut survivors of the 2D (label 1) and of the negated 2D (label 0); `artifact` = P(label 0), and a
candidate above the label-free threshold `t_free` is more typical of the negated survivors. Field folds keep each
candidate out of its own context. Needs torch and tabicl; the first use downloads the model weights. Writes
`scores.parquet`. Without the ranker no candidate is dropped by it (`artifact_score` NaN).

## 5. lines

Selects the candidates that pass the cuts (line, not broad, no dipole, not crowded) and the ranker, with an observed
equivalent width of at least 5 A (a line on a continuum <= 0 has no width and is kept), at most five per object;
refines each line's centre to 0.1 column; fits the lines its redshift predicts with its own line image ([O III] 5008
with 4960 and H-beta; He I 10833 with Pa-gamma); gives each line a class from these fits and the cleaning's decision
at the line. Writes `lines.parquet` (one row per line: `line_id` = id x 10 + rank, column, wavelength, S/N values,
width, EW, forced-fit amplitudes and errors, `ownership` = the cleaning's decision), `anchors.parquet`,
`objects.parquet` (a first per-object class, kept for reference), `passed_cuts.parquet` and `errors.csv`.

## 6. identity

For each line of each object and each neighbour within 8 rows that has a 2D: the line's flux on its own trace in both
2D spectra (rows 15 +- 3, columns +- 5, local background subtracted), converted to count rates with the grism
response of each module (`data/grismr_response.csv`), under both hypotheses of which line is the original. Two lines
are `identical` when the count rates agree within 10% under either hypothesis, and the `same_line` when, in addition,
the other 2D has a finder candidate with calibrated S/N > 5 within 3 columns of the copy column. Writes
`pairs.parquet`.

## 7. ownership

Joins same-line pairs into physical lines. For every physical line with two or more claimants, fits each claimant's
line image alone in the 2D of every claimant (the cleaning's fit, with each 2D's own row background) and compares
the claimants pairwise over the 2D spectra that fitted both, so that each object's advantage in its own 2D cancels.
The claimant that wins its worst comparison by the most is the primary owner, unless the module evidence of the
pairs names one. A line held by two or more fitted claimants is `ambiguous` (with that primary owner and its margin);
a line the cleaning subtracted is a `neighbour`'s; any other line is `own`. An [O III]+H-beta or He I+Pa-gamma system
takes the status of its brightest line. Writes `lines.parquet` (line list plus `pline`, `system`, `status`, `primary`,
`margin`, `n_claimants`, `claimants`), `fits.parquet` and `owners.parquet`.

## 8. vetoes

Measures each line in its own 2D: distance to the data ends, the share of its flux outside the object's light rows,
the continuum change across it and the share of its S/N^2 in two pixels. Vetoes: `pixel` (two pixels hold >= 80% of
the positive S/N^2 within 7 x 7 pixels: an unresolved hot pixel or cosmic ray) and `boundary` (the continuum S/N
changes by >= 50% across the line, unless one redshift explains it together with another line). Own and ambiguous
lines with a veto get status `vetoed`. `flag_edge` (within 20 columns of the data end) and `flag_streak` (>= 60% of
the flux outside the light rows) are flags only: blind checks found real lines among them. Writes `lines.parquet`.

## 9. redshift

For each object, the lines it primarily owns (a shared line whose primary owner has no line of its own there is used
by its brightest member). Every line is tried as every line of a 21-line list; a hypothesis explains the lines within
3 columns of its predicted lines, a forced [O III] 4960 or Pa-gamma detection counts as an explained partner, and
fixed physical vetoes apply ([O III] 4960 and H-beta need 5008; the 4960 deficit; doublet ratios). The solution
explains the most lines (two or more), then has the largest summed S/N. A chance control (all lines but the brightest
moved by 0.3%) decides which pairs of identities need a third line. Without a solution, the single-line policy uses
the 4960 deficit: below 2 sigma O3-compatible single, at least 3 sigma H-alpha, else single. Writes
`objects.parquet`, `lines.parquet` (identity and class of each line) and `control.json`.

## 10. catalogue

The final `lines` and `objects` tables (columns in [outputs.md](outputs.md)) as Parquet, CSV and FITS, with a
`README.md`. Object id, survey, field and position take the object table's column names; `[output_columns]` renames
any column; `[catalogue].copy_columns` copies object-table columns into the objects table.

## Running time

The EIGER and ASPIRE data (26,476 targets, 229,495 catalogued objects; 11,159 lines) take 37 minutes with 14 worker
processes on an 18-core Apple M5 Max, half of it for the cleaning; the table is in [validation.md](validation.md).
With many workers, set `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` so that each worker uses one thread, as the
production run did. It left `VECLIB_MAXIMUM_THREADS` unset; setting it changes the ranker's probabilities in their
last float32 digits.
