# Outputs

The final tables are in `OUT/catalogue/`: `lines` and `objects`, each as Parquet, CSV and FITS, with a README.md that
repeats the descriptions below. The object id, survey, field, ra and dec columns take the names of your object table
(`[columns]`), and `[output_columns]` renames any column. Ids in `primary` and `claimants` are object ids; -1 means
none.

Statuses of a line:

- `own`: only this object's 2D holds the line.
- `ambiguous`: several objects' 2D spectra hold the same photons (`n_claimants` > 1); `primary` is the claimant whose
  line image fits best over their 2D spectra, and `margin` its mean chi-square advantage per 2D over the closest
  rival. Most such lines cannot be assigned from the data.
- `neighbour`: the cleaning gave the line to a neighbour (`primary`: that neighbour).
- `vetoed`: an artifact (`veto`: pixel or boundary).

Classes of an object (`best_class`), from the lines it primarily owns: `O3+Hb` ([O III] 5008 with 4960 and/or
H-beta), `O3-compatible single` (one line whose [O III] 4960 partner is consistent with non-detection), `Ha` (one
line that cannot be [O III] 5008 because its 4960 partner is missing by >= 3 sigma, or an H-alpha solution),
`HeI+Pag`, `SIII`, `Pab`, `Paa` (other solutions, named after the family of their brightest line), `single` (one line
without identity) and `none` (no line it primarily owns survives).

## lines (one row per line of the line list)

- `line_id`: line identifier: id x 10 + rank
- `id`: object whose 2D spectrum holds the line
- `rank`: rank of the line within its object by calibrated S/N (1 = brightest)
- `survey`: survey of the object
- `field`: field of the object
- `ra`: object RA (deg)
- `dec`: object Dec (deg)
- `column`: 2D column of the line (fractional; refined centre)
- `finder_column`: column found by the finder
- `wavelength_a`: observed wavelength (A)
- `cal_snr`: calibrated S/N of the line in this 2D
- `local_sig`: S/N over the local scatter of the finder's S/N curve
- `width_kms`: fitted velocity FWHM (km/s)
- `ew_obs_a`: observed equivalent width (A; NaN on a continuum <= 0)
- `artifact_score`: ranker artifact score (NaN without the ranker)
- `cleaning_decision`: the cleaning's decision at the line (own, neighbour, ambiguous, blended, unexplained,
  continuum_leftover)
- `z_if_o3`: redshift if the line is [O III] 5008
- `s5008`: forced-fit S/N of [O III] 5008 at the line
- `s4960`: forced-fit S/N of [O III] 4960 predicted by it
- `shb`: forced-fit S/N of H-beta predicted by it
- `ratio_4960_5008`: forced-fit 4960 / 5008 amplitude ratio
- `s_pag`: forced-fit S/N of Pa-gamma if the line is He I 10833
- `o3_testable`: the window of the 4960 line it predicts as [O III] 5008 lies on valid data (copy test possible)
- `o3_mismatch`: copy test: significance (sigma) of the 4960 window's difference from a scaled copy of this line
- `o3_unexplained`: copy test: share of the 4960 window's signal that a scaled copy of this line does not explain
- `o3_consistent`: the line can be [O III] 5008: testable, 4960 not brighter, and not (mismatch >= 8 and unexplained
  >= 0.85)
- `pline`: physical line: lines of different objects with the same pline are the same photons
- `system`: line_id of the brightest line of the line's [O III]+H-beta or He I+Pa-gamma system (else its own)
- `status`: own (only this object's 2D holds it), ambiguous (several objects' 2D spectra hold it), neighbour (the
  cleaning gave it to a neighbour) or vetoed (artifact)
- `primary`: primary owner (object id): the best-fitting claimant for an ambiguous line, the object itself for an own
  line, the cleaning's main neighbour for a neighbour's line (-1 when unknown)
- `margin`: primary owner's mean chi-square advantage per 2D over the closest rival (ambiguous lines)
- `n_claimants`: objects whose 2D spectra hold the physical line
- `claimants`: their ids (;-separated)
- `identity`: rest-frame line in the redshift solution of the object that classifies it (e.g. O3_5008)
- `line_class`: class of that solution (none when the line is in no object's solution)
- `veto`: veto names (pixel, boundary; ;-separated)
- `flag_edge`: within 20 columns of the data end (flag only)
- `flag_streak`: most of its light outside the object's light rows (flag only)
- `flag_flux_loss`: calibrated S/N above 10 and less than half of its LINE2D light left in the cleaned 2D (flag only)
- `d_edge`: columns to the nearest end of the valid trace data
- `streak`: share of the positive flux in columns +-1 outside the object's light rows
- `jump`: relative change of the continuum S/N across the line
- `pixel`: share of the positive S/N^2 within 7 x 7 pixels held by the two largest pixels
- `survival`: share of the line's LINE2D light left in the cleaned 2D (profile-weighted, 3 columns; 0 without positive
  LINE2D light there)

## objects (one row per object with at least one line)

- `id`: object
- `best_class`: O3+Hb, O3-compatible single, Ha, HeI+Pag, SIII, Pab, Paa, single, or none (no line it primarily owns)
- `z`: redshift of the class (NaN for single and none)
- `n_explained`: lines explained by the redshift
- `n_forced`: doublet partners detected by forced fits (counted in n_explained)
- `explained`: rest-frame lines explained (;-separated)
- `alt_class`: another family explaining the same lines (degenerate solution)
- `class_line_wavelength_a`: observed wavelength of the brightest explained line (A)
- `class_ambiguous`: the class rests on a line that several objects' 2D spectra share
- `bright`: detection band brighter than 22.5 mag with an O3 or H-alpha class (a warning)
- `n_lines`: lines in the object's 2D
- `n_own`: of them own
- `n_ambiguous`: ambiguous
- `n_neighbour`: a neighbour's
- `n_vetoed`: vetoed
- `survey`: survey
- `field`: field
- `ra`: RA (deg)
- `dec`: Dec (deg)

Columns listed in `[catalogue].copy_columns` follow, copied unchanged from the object table.

## Intermediate products

Each stage folder of a run keeps its tables (see [postprocessing.md](postprocessing.md)): `clean/` (cleaned 2D and
decision maps per target, features), `calibration/noise.parquet`, `finder/candidates.parquet`,
`ranker/scores.parquet`, `lines/` (line list, anchors, first classes, candidates that passed the cuts),
`identity/pairs.parquet`, `ownership/` (lines, fits, owners), `vetoes/lines.parquet`, `redshift/` (objects, lines,
control.json). Stages that process objects one by one also write `errors.csv`: objects that failed, with the error,
while the run went on.
