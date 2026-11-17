# Validation

Three kinds of check stand behind this package: equivalence with the research pipeline that produced the adopted
catalogue, a synthetic end-to-end test that runs anywhere, and the scientific checks that chose the rules.

## 1. Equivalence with the research pipeline

Each module was ported from the research code with the same arithmetic (each module docstring names its source, a
path in the original, unpublished project). The package was run on the EIGER and ASPIRE NIRCam F356W grism data and
compared with the stored production outputs, column by column. Equality is exact (NaN equals NaN) unless stated.

| Stage | Inputs of the check | Compared with | Result |
|---|---|---|---|
| clean | 16 targets covering every decision type and streak models | production cleaning run | 64 arrays bit-identical; feature, band and streak tables equal to 1e-14 (the stored tables went through CSV) |
| line image | 25 targets | research line-image function | bit-identical |
| calibrate | full noise pool | production noise samples | same 2,000 objects; 732,000 samples identical |
| finder | 240 targets; negated 2D of 20 targets | production candidates | 1,828 candidates x 28 columns identical; 106 negated identical |
| ranker | production candidates, folds, 40 features | production scores | 13,741 scores identical |
| lines | production candidates, scores and cleaning; all 26,476 targets | production line list | 11,159 lines x 19 columns identical; forced-fit columns equal to the production anchor merge |
| identity | the lines above | production pairs | 142,684 pairs x 17 columns identical, same row order |
| ownership | the lines and pairs above, production cleaning features | production refit and step-1 catalogue | 20,213 fits, 2,384 physical-line decisions, and status, primary, margin and claimants of 11,159 lines identical |
| vetoes | the lines above | production step-3 lines | 11,159 lines x 10 columns identical (88 vetoed) |
| redshift | the lines above | production classes | 6,801 objects x 11 columns and 11,159 line identities identical |
| catalogue | the tables above | production catalogue_v2 | 11,159 lines x 23 columns and 8,623 objects x 18 columns identical |

Finally the whole pipeline was run from the raw inputs alone (`python -m grism_postproc.run --ranker --workers 14` with
the configuration of `examples/eiger_aspire/` without its `[trace]` section, all 26,476 targets, Python 3.14 with pandas
2.3, torch 2.11 and tabicl 2.2). Every stage reproduces production: the cleaned 2D spectra of all 26,476 targets
(decision, clean, model and streak arrays bit-identical; the feature table equal to 8e-13, the precision of production's
stored CSV round trip), all 732,000 noise samples, all 198,193 candidates and 153,149 negated candidates (28 columns
each), all 13,741 ranker scores, and then the same lines, pairs, fits, owners, vetoes, classes and final tables as in
the table above. The ranker's TabICL probabilities depend on the thread count of the numerical libraries in the last
float32 digits: with `VECLIB_MAXIMUM_THREADS=1` (Apple Accelerate) they differ from production by up to 7e-7, which
changed no selection; with that variable unset they are identical.

The catalogue adds 14 line columns that catalogue_v2 left out (the finder's column, the forced-fit S/N values, the
cleaning decision, the system and the veto measures). Its two reference-label columns are not produced; such columns
can be copied from the object table with `[catalogue].copy_columns`.

The comparison scripts read the production outputs, which exist only in the original project, so they are not part
of this repository.

### Running time

The run from raw inputs above, with 14 worker processes on an 18-core Apple M5 Max:

| Stage | Time | Output size |
|---|---|---|
| clean | 18.3 min | 2.6 GB (cleaned 2D of every target) |
| calibrate | 15 s | 6 MB |
| finder, finder --negate | 3.2 min, 2.8 min | 73 MB, 56 MB |
| ranker | 6.7 min (one process) | 0.2 MB |
| lines | 34 s | 5 MB |
| identity | 2.3 min | 7 MB |
| ownership | 75 s | 3 MB |
| vetoes | 54 s | 2 MB |
| redshift | 36 s | 3 MB |
| catalogue | 2 s | 13 MB |
| total | 37 min | 2.8 GB |

### Version 0.2: the [O III] copy test

Visual inspection showed objects classed as [O III] emitters whose 4960 line had a different 2D shape or width than
the 5008 line, or was brighter than it. Version 0.2 requires the 4960 window to be a copy of the 5008 window (Step 3,
item 7 of [postprocessing.md](postprocessing.md)). Rerun on the same data, it changes the class of 82 of 8,623
objects and nothing else apart from those objects' line identities (and the status of one line, through its system):

| Reason | Objects that lose an [O III] class |
|---|---|
| the 4960 window lies off the data (the 4960 cannot be measured) | 36 |
| the copy test finds a different shape | 20 |
| the 4960 is brighter than the 5008 | 11 |

They become `single` (66) or `HeI+Pag` (1); one more O3+Hb object becomes O3-compatible single. In addition, 14
`Ha` objects become `single`: their "missing 4960" had been measured in a window partly off the data.

Before the thresholds were fixed, the 4960 copy statistic was examined on all 4,597 [O III] classes. The cut was
set where its exclusions look obvious and where few known emitters fail it, using only the training and development
fields. In those fields the known emitters classed [O III] at their known line change from 178 to 177 (development)
and from 608 to 606 (training). Visual inspection of all 67 objects: the off-data and brighter groups are all
unrelated light or missing data; most shape failures show unrelated light at the 4960 position, but a few are faint
noise-dominated windows, and in one known emitter (69512, a test field) another source's continuum residual crosses
the 4960 window while the 4960 line itself matches.

### Version 0.3: curved traces (`[trace]` model)

**Where copies really land.** For 5,152 bright lines (calibrated S/N ≥ 15) whose copy the other object's 2D detects,
the copy's observed row was compared with three predictions: the catalogue offset (used by the identity step), the
exposure-table offset (used by the cleaning for one-module targets) and the curved traces of both objects
(`traces.py` with F. Sun's NIRCam GRISMR polynomials). Robust scatter of observed minus predicted row, in rows:

| Distance along the dispersion | Copies | Catalogue offset | Exposure-table offset | Curved traces |
|---|---|---|---|---|
| 0–100 columns | 1,548 | 1.07 | 1.05 | 1.07 |
| 100–250 | 1,778 | 1.60 | 1.28 | 1.17 |
| 250–450 | 1,233 | 2.47 | 1.69 | 1.37 |
| 450–905 | 593 | 3.72 | 1.98 | 1.47 |

About 1.1 rows is the measurement floor (the scatter for close neighbours). Curved traces bring distant neighbours
close to it. They also move the predicted copy column by a median of 0.9 columns (more than 3.8 for 10% of pairs).

**Effect on ownership** (first step: curved traces in the identity and ownership steps only; same line list as version
0.2; identity, ownership, vetoes, redshift and catalogue rerun): same-line links 7,400 → 8,787 (6,607 kept, 2,180 new,
793 lost). The new links are mostly pairs whose copy was looked for in the wrong column, far along the dispersion:
beyond 450 columns 675 links are new against 455 kept. The lost links are spread evenly over distance and mostly fail
the 10% flux match at the corrected position (741), which looks like churn at that threshold. Line status: 638 lines own
→ ambiguous, 343 ambiguous → own; among lines ambiguous in both, the primary owner changes for 579 of 4,716 (crowded
groups where several claimants fit almost equally). Object classes change for 622 of 8,623 objects, mostly to or from
`none`. Known emitters in development and training fields: kept 191 → 191 and 658 → 657; classed [O III] 177 → 178 and
606 → 607; primary owner of their line 177 → 174 and 603 → 605. In visual checks, most own → ambiguous changes show the
line in the claimant's 2D near the curved-trace row, closer than to the constant-offset row.

**Curved traces in the cleaning** (version 0.3: the whole run from the cleaning on, with the same finder candidates and
ranker scores). The cleaning finds the same 56,246 features, which are detected before any neighbour is placed. 3,596 of
the 56,237 features found in both runs (6.4%) change decision, mostly among ambiguous, blended, subtract and target (578
blended → ambiguous, 474 ambiguous → blended, 410 ambiguous → target, 400 target → ambiguous), and 1,933 of the 15,070
features subtracted in both runs change main neighbour. The curved-trace placement fits better where the positions
differ most. Among 13,137 features subtracted by the same neighbour in both runs, when that neighbour's row moves by
more than 2 rows (155 features) its line image fits better in 67% of them and worse in 28% (median χ² change −15.8);
when it moves by 1–2 rows (1,933 features), 47% better and 40% worse; below 1 row the line image's own row shift (up to
±1.5 rows) absorbs the difference. Against the first step, the status of 68 lines changes (all to or from neighbour) and
the class of 33 objects; known emitters kept in development fields 191 → 192, classed [O III] 178 → 179; training fields
unchanged. The light the cleaning leaves behind does not change: the cleaning's feature rule applied to the cleaned 2D
of every target outside the test fields finds 61,953 features with curved traces and 61,987 with constant offsets. These
residuals come from the shapes of the line and continuum models, not from their positions.

**Version 0.3 against version 0.2** (curved traces in every step): same-line links 7,400 → 8,787; 635 lines own →
ambiguous and 342 ambiguous → own; classes change for 653 of 8,623 objects; known emitters in development and training
fields: kept 191 → 192 and 658 → 657, classed [O III] 177 → 179 and 606 → 607, primary owner of their line 177 → 174 and
603 → 605. With 8 workers, the cleaning took 32 minutes and the identity step 11 minutes, with a peak memory of 10.9 GB
for the run and all its workers.

## 2. Synthetic end-to-end test

`tests/test_pipeline.py` builds a small field in the input format (`tests/synthetic.py`): an [O III] emitter at
z = 6 with H-beta, a neighbour 40 columns along the dispersion and one row across it whose 2D spectrum is cut from the
same detector pixels, and six objects without lines. The whole pipeline runs on it (about 20 s). The test checks
that the emitter's lines are found and classed O3+Hb at its redshift, that the neighbour's copies of the lines share
the emitter's physical lines with the emitter as primary owner and give the neighbour no class, and that the
configured column names reach the outputs. `tests/test_config.py` and `tests/test_rules.py` check the column mapping,
the input checks and the ownership and redshift rules on small hand-made inputs.

## 3. Scientific checks of the rules

The rules were fixed before scoring, chosen on development fields with known [O III] emitters (labelled objects with
a redshift) and blind visual checks (figures shown without the decision), and the test fields were scored once at
the end. The labels are not truth: [O III] 5008 is very likely real, the 4959 line may be undetected, and some
objects are single-line emitters.

- Ownership. Three refit variants that forced one owner per line failed their blind checks: most lines held by
  several objects' 2D spectra look ambiguous in the images (16 of 29 decided lines in one check, 17 of 28 in
  another). The adopted rule reports such lines as ambiguous with a primary owner. Development fields: of the 192
  known emitters whose [O III] 5007 line is selected, 191 keep it (own or ambiguous) and the labelled emitter is its
  primary owner in 177.
- Redshift. A blind check of 22 class changes judged 16 of 17 to favour the new class. The chance control finds
  [O III] 5008 + 4960 in 314 objects against 4.5 by chance, while H-alpha + [N II] or [S II] pairs arise by chance as
  often as in the data and need a third line.
- Vetoes. In a blind check the pixel and boundary vetoes removed only junk (3 of 3 and 2 of 2), while edge and streak
  rules removed real lines (6 of 9 and 5 of 8), so the latter are flags only. About 28% of the kept development lines
  were judged junk (continuum residuals, weak features): the vetoes remove only clear artifacts.
- Flux loss (version 0.4). A blind check of 300 random kept lines of version 0.3 (training and development fields,
  rules written before judging, unsure as a separate verdict) judged 13 junk (4.3%; 95% interval 2.5-7.3%), 34 unsure
  and 253 real; the doubt is concentrated at calibrated S/N 5-6. Among lines above S/N 10, the flux-loss flag marks 40
  of 3,381: a blind check of all of them gave 27 junk, 10 unsure and 3 real, against 2 junk among 38 random unflagged
  lines; it marks none of 500 known [O III] emitters' lines. Above S/N 10, junk among unflagged lines is about 2.2%,
  mostly long diagonal streaks crossing the trace (fixed detector features that no star-streak model predicts).
  Rerun on the version 0.3 run, the vetoes and catalogue stages change no existing column of either table; survival
  equals the measure of the exploration (explore/line_significance/remainder.py) to 7e-15 on all 9,212 kept training
  and development lines, and the same 40 lines are flagged there.
- Completeness. A faint [O III] tier (calibrated S/N 4-5 with a detected 4960) was rejected: a blind check judged
  only 5 of 18 admissions real doublets.
- Test fields (204 known emitter units, scored once; research baseline catalogue -> this catalogue): selected
  185 -> 185, kept by their object 176 -> 184, classed [O III] 151 -> 175 (primary owner the labelled emitter in 174),
  O3+Hb where the 4960 line should be detected 108 of 112 -> 106 of 116.

## 4. Limitations

- Neighbours far along the dispersion are placed on the catalogue row offset; for a target's line seen in a
  neighbour's 2D, the neighbour's 2D puts it within one row of that offset for 75% of neighbours within 100 columns
  but only 20% beyond 450 columns (trace curvature with wavelength). Not corrected.
- Most shared lines stay ambiguous; `primary` and `margin` rank the claimants but do not prove ownership.
- The finder searches `LINE2D`, as the production catalogue did. Searching the cleaned 2D (`finder --source`) is
  possible but has not been validated.
- Production's noise pool left out 851 known emitters (a list derived from the labels, not in this repository);
  without that list the calibrated S/N values near the threshold change slightly.
- Only NIRCam F356W GRISMR data of EIGER and ASPIRE were used. Other filters or instruments need the constants of
  `instrument.py`, the response file and the line sets changed, and these checks repeated.
