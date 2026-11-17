# Post-processing of NIRCam grism spectra

This document explains how `grism_postproc` turns the 2D grism spectra of a field into a catalogue of emission lines,
their owners, and one redshift per object. For every step it states the purpose, the rules and the thresholds.
File formats are in [inputs.md](inputs.md) and [outputs.md](outputs.md); the checks are in
[validation.md](validation.md). Each module's docstring in `src/grism_postproc/` gives the remaining details.

## 1. The problem

In slitless spectroscopy every object in the field is dispersed onto the detector. A target's 2D spectrum therefore
contains more than the target's own light:

- the spectra of neighbours whose traces overlap it, including their emission lines;
- positive and negative bands left where the continuum of bright sources was subtracted;
- diffraction streaks of bright stars;
- hot pixels and cosmic rays.

In addition, one emission line can appear in the 2D spectra of several objects. The post-processing removes the light
of other sources, finds the lines, decides which object each line belongs to, removes artifacts, and gives each object
one redshift that explains its lines.

## 2. Terms

- **2D spectrum.** An image of 31 rows (across the dispersion) by 901 columns (along it), 10 Å per column starting at
  3.1005 µm. The object's own trace is row 15. `LINE2D` is the 2D spectrum after an upstream subtraction of a smooth
  continuum; `WHT2D` is its inverse variance.
- **Target's rows.** The rows within 2 of row 15, plus the rows where the target's F356W light, summed along the
  dispersion, reaches 10% of its peak.
- **Line image.** The shape that an emission line of an object takes in a 2D spectrum: the object's F356W image,
  resampled to grism pixels (0.0629″) and centred on the line. Module-B exposures disperse in the opposite direction,
  so in them the line image is mirrored left to right. The line finder takes the light inside the object's catalogue
  bounding box; the cleaning and the ownership fits take the object's own segment of the image, split from adjacent
  catalogued sources.
- **Neighbour and copy.** A neighbour offset from the target by dx columns along the dispersion and dy rows across it
  appears in the target's 2D at +dx in module-A exposures and, mirrored, at −dx in module-B exposures. A neighbour's
  line seen in the target's 2D is a copy of that line.
- **Calibrated S/N.** The formal S/N of a line fit divided by the scatter of the same S/N measured at random columns of
  real spectra. `WHT2D` underestimates the noise, so the formal S/N is 1.2–1.8 times too high.
- **Physical line, claimants, primary owner.** Lines in several objects' 2D spectra that are the same photons form one
  physical line. The objects whose 2D spectra hold it are its claimants. The primary owner is the claimant whose line
  image fits the line best.

## 3. Overview

| Step | Question | Result |
|---|---|---|
| 1. Clean | Which light in a target's 2D spectrum is not the target's? | cleaned 2D spectrum; a decision for every feature |
| 2. Find | Where are the line candidates? | candidates with their test measures |
| 3. Select | Which candidates are real lines? | line list with forced doublet fits |
| 4. Match | Which lines of two objects are the same photons? | same-line pairs |
| 5. Own | Which object does each line belong to? | status and primary owner of each line |
| 6. Veto | Which lines are artifacts? | vetoes and flags |
| 7. Redshift | Which redshift explains an object's lines? | class and redshift of each object |
| 8. Catalogue | | lines and objects tables |

## 4. Inputs

- **An object table** with every catalogued object of each field: the targets, and every object whose light can reach
  their spectra. Each object needs an id, field, position, F356W magnitude, F356W mosaic position, local background
  and segment bounding box, and the paths of its 2D spectrum and image cutout. The configuration file maps these
  names to the columns of your table.
- **A 2D spectrum per object**: `SPEC2D`, `LINE2D`, `WHT2D`, and a table `STATS` with one row per exposure (its
  module and the object's detector position).
- **An image cutout per object** with the F356W band, 0.03″ pixels and a WCS.

## 5. Step 1 — Clean each 2D spectrum

**Purpose.** Remove the light that is not the target's, modelling it only from F356W images, and record what was done
with every feature.

**Neighbours.** Catalogued objects of the same field within 0.02°, brighter than 26.5 mag, whose trace reaches the 2D
spectrum (|dy| ≤ 17 rows, |dx| < 905 columns). When the target was observed in one module only, a neighbour's offset
comes from the exposure tables (the mean detector offset over the shared exposures); otherwise it comes from the
catalogue positions. With a trace model (Step 4, *Trace geometry*), each neighbour is placed along the curved traces
instead: at every column of the target's 2D, its own column and its row come from both objects' traces, per module,
and it is kept at the columns where its spectrum has data and its row is within 17 rows. Its line images (method
step 3), its continuum profile (step 5) and the rows left out of the streak test (step 1) then follow its trace.

**Method.**

1. **Star streaks.** A star brighter than 16 mag within 300 rows and 1,500 columns leaves diffraction streaks:
   straight lines through the point where the star's wavelength would be zero, spaced by the angle λ / 1.32 m (the
   size of a mirror segment), which is 7–12 rows here. The 2D spectrum is summed along these lines, and the strength
   of the periodic pattern is compared with the same sums along lines that converge on points with no star. Streaks
   are detected when the false-alarm score exceeds 8.8, just above the highest score among 168 control objects
   without bright stars. Detected streaks are fitted outside the target's rows (each streak with a smooth brightness
   along its length, streaks one period apart tied together) and subtracted everywhere. This is the default streak
   model; `[streaks] model` replaces it by another one with the same interface (`streak_models.py`,
   [inputs.md](inputs.md)).
2. **Features.** The S/N image (`LINE2D` × √`WHT2D`, rescaled so that pixels off the trace scatter by 1) is smoothed
   with a 3 × 3 box. A feature is a connected region above 3σ that contains a peak above 7σ and has at least 8 pixels;
   σ is the robust scatter of the smoothed image. A feature weaker than 10% of the continuum under it, or longer than
   60 columns, is continuum structure and is left untouched.
3. **Fit.** Each remaining feature is fitted on the pixels within 3 pixels of it. The window is the feature's columns
   ± 8; in each row, the median of the window outside the feature is subtracted first. The fit uses the target's line
   image and the line image of every neighbour whose spectrum covers the feature and whose image falls at least half
   on the fitted pixels. Each image has a free width (Gaussian σ of 0.5, 1.2, 2.5 or 5 columns), shear (−0.25, 0 or
   +0.25 columns per row, for a velocity gradient), row shift (up to ±1.5 rows), column shift (up to ±3 columns) and
   non-negative amplitude. The neighbour whose image alone fits best is kept; up to two more are added if each lowers
   χ² by at least 25.
4. **Decision.** A neighbour takes part only if its line image alone lowers χ² by at least 25. A component of the
   joint fit is *needed* when removing it raises χ² by at least 25.
   - Off the target's rows: the neighbours' line images are subtracted (*subtract*). Without a neighbour, the feature
     is kept (*unmodelled*).
   - On the target's rows, without a neighbour: kept, as *target* if the target's line image lowers χ² by at least
     25, otherwise as *unmodelled*.
   - On the target's rows, with neighbours: neighbours needed and target not → *subtract*; both needed → *blended*
     (the neighbours' part is subtracted, the target's part kept); target needed and neighbours not → *target*
     (kept); neither needed on top of the other → *ambiguous* (kept).
   - A neighbour within 3 rows of row 15 never takes light from a feature on the target's rows: such a feature is
     *ambiguous* and kept, although farther neighbours needed on top of it are still subtracted.
5. **Continuum bands.** The upstream continuum subtraction leaves positive and negative bands along bright traces.
   The neighbours' continuum image is the continuum (`SPEC2D` − `LINE2D`) minus the target's part, which is its F356W
   row profile times a non-negative amplitude per column, fitted jointly with the neighbours' profiles. This image and
   its first and second derivatives across the rows (a band too bright, shifted, or too wide) are fitted, column by
   column, to the 2D spectrum after step 4, outside the target's rows and the features. The amplitudes of each column
   are predicted from the nearby columns (Gaussian weights, σ = 3 columns). Across the target's rows the band model is
   filled in from the rows just outside.
6. **Smooth surface.** A 2D spline (knots every 15 columns and 4 rows, curvature penalty 3) is fitted outside the
   features and the target's protected rows (the rows where its line image reaches 2% of its peak). Across the
   protected rows the surface is a straight line in each column through the 3 rows on each side.

**Result.** Cleaned 2D = `LINE2D` − streaks − subtracted line images − bands − surface. No pixel is masked and the
weights are unchanged. The decision map and the table of features are kept: Step 3 uses the map to mark the lines
that the cleaning gave to a neighbour, and Step 5 uses the table to name that neighbour.

The line search (Step 2) runs on `LINE2D`, not on the cleaned 2D, because the catalogue was validated that way. The
cleaned 2D spectra are a separate product.

## 6. Step 2 — Find line candidates

**Purpose.** Find every line-like peak in the target's `LINE2D` and measure what separates real lines from noise and
contamination.

1. **Templates.** The target's line image in two shapes, each at three velocity widths (FWHM 0, 300 and 1,000 km/s):
   - *galaxy*: its F356W light, mixed with its mirror image by the fraction of module-B exposures;
   - *compact*: the same light summed into one column and blurred by the line spread function (σ = 0.95 columns).
2. **Scan.** At every column, each template plus a local constant and slope is fitted to all rows, weighted by
   `WHT2D`, over a window reaching 5 columns beyond the template on each side. The S/N of the template's amplitude,
   maximised over templates, forms an S/N curve along the spectrum. Candidates are the local maxima of this curve with
   formal S/N > 3, at least 15 columns apart.
3. **Calibrated S/N.** The formal S/N is divided by the robust scatter (1.4826 × median absolute deviation) of the same
   S/N curves sampled every 15 columns in 2,000 random targets, separately for each survey, template shape and width.
4. **Tests**, each with the candidate's own template:

   | Test | Measure | Rejects |
   |---|---|---|
   | Local structure | S/N divided by the scatter of the S/N curve 20–80 columns away on both sides (`local_sig`) | noise peaks, wiggles, bands |
   | Trace | S/N on row 15 divided by the best S/N with the template shifted by up to ±8 rows (`row0_ratio`) | neighbours' lines, which prefer their own rows |
   | Coverage | share of the template's light on columns with data | lines at the edge of the data |
   | Width | best velocity FWHM between 0 and 3,000 km/s | continuum bands (broad) |
   | Dipole | depth and width of a negative dip next to the line, beyond the template's own sidelobes | wiggles and band edges |
   | Crowding | number of candidates with calibrated S/N > 5 in the spectrum | band-like spectra |

A candidate is a **line** when its calibrated S/N > 5, `local_sig` > 4, `row0_ratio` ≥ 0.8, and at least 99% of its
template's light falls on columns with data. Candidates are tested from the brightest down, and the columns reached by
an accepted line are left out of the sidebands of fainter candidates, so that [O III] 5008 does not count as
structure around 4960.

The same search also runs on −`LINE2D`, the negated 2D spectrum. Every candidate found there is junk; the optional
ranker of Step 3 uses them.

## 7. Step 3 — Select lines

1. **Cuts.** Keep the lines of Step 2 that are not broad (≥ 1,000 km/s), not dipoles (a dip deeper than 3 and than
   half the line's calibrated S/N, at least 3 columns wide), and not in a crowded spectrum (more than 10 candidates
   with calibrated S/N > 5).
2. **Ranker (optional).** TabICL, a pretrained model for tables used without training, compares each kept candidate's
   18 test measures with those of the kept candidates of the real 2D spectra (labelled real) and of the negated 2D
   spectra (labelled junk). The production run also gives it 40 catalogue columns and each candidate's row and S/N
   profiles. TabICL returns the probability that the candidate is junk. The candidate is dropped when this
   probability exceeds the fraction of junk in the comparison set, that is, when it is more typical of the negated
   spectra than of the real ones. The fields are split into folds, and a candidate is never compared with candidates
   of its own fold.
3. **Equivalent width.** Keep lines with an observed equivalent width of at least 5 Å: the line amplitude divided by
   the continuum level under it (median over ±15 columns, without the central ±3). A line on a continuum ≤ 0 has no
   equivalent width and is kept.
4. **Number.** Keep at most 5 lines per object, the brightest by calibrated S/N.
5. **Position.** Refine each line's column in steps of 0.1 within ±1 column, to the largest fitted S/N.
6. **Forced fits.** Take the line as [O III] 5008 and fit [O III] 4960 and Hβ at their predicted columns together
   with it (same template, free amplitudes, local constant and slope). Take it as He I 10833 and fit Pa-γ 10941 the
   same way.
   - `o3_ok`: the copy test below passes, and 4960 is detected at ≥ 2σ, is fainter than 5008, and lies within
     3σ + 30% of 5008 / 2.98.
   - `hei_ok`: Pa-γ is detected at ≥ 4σ and is fainter than He I.
7. **Copy test.** If the line is [O III] 5008, the 4960 line must be a copy of it: 2.98 times fainter, with the same
   2D shape and width. The test compares two windows of ±8 columns on the object's light rows (where its F356W
   profile reaches 10% of its peak, ±1 row): one around the line and one around the predicted 4960. Each row's median
   10–30 columns away is subtracted first. The line's window is moved onto the 4960 window (with an extra shift of up
   to ±1.5 columns) and scaled to fit it. Two numbers describe what is left over:
   - `o3_mismatch`: how significant the leftover is, in σ (χ² of the leftover against its noise, each pixel capped at
     5σ);
   - `o3_unexplained`: the share of the 4960 window's signal that the scaled copy does not explain.

   The line can be [O III] 5008 (`o3_consistent`) only when the 4960 window lies on valid data (`o3_testable`: at
   least 90% valid pixels), the forced-fit 4960 is not brighter than the 5008, and not both `o3_mismatch` ≥ 8 and
   `o3_unexplained` ≥ 0.85. These thresholds mark obvious differences only. Of 786 known [O III] emitters in the
   training and development fields, 3 fail: two because their 4960 lies off the data, one by shape.
8. **Line class**, in this order: neighbour (the cleaning gave this light to a neighbour); O3+Hb (`o3_ok`); HeI+Pag
   (`hei_ok`); Ha (the 4960 window can be measured, and the predicted 4960 would be detected at ≥ 2σ but is weaker
   than the allowed range, so the line is not [O III]); single.
9. **Cleaning decision.** The decision of Step 1 at the line (row 15 ± 2, column ± 2) is attached.

## 8. Step 4 — Match lines that are the same photons

**Why.** A bright line of object A also falls on the trace of a neighbour B and is found again in B's 2D spectrum.
Without a match, it would be counted twice.

For every line of A and every neighbour B within 8 rows that has a 2D spectrum:

1. **Predicted column.** The copy lies in B's 2D at A's column − dx (module A) or + dx (module B). With a trace
   model (below), the copy's column and its row come from both objects' curved traces instead.
2. **Sighting.** B's 2D has a Step-2 candidate with calibrated S/N > 5 within 3 columns of that column.
3. **Identical flux.** In each object's own 2D, sum `LINE2D` over its own trace (rows 12–18) and the line's columns
   ± 5, after subtracting each row's median 8–30 columns away. Divide each flux by the grism response at its
   wavelength (NIRCam modules A and B, from the JWST calibration files) to get a count rate. In a 2D that combines
   both modules a copy holds only one module's exposures, so its count rate is scaled by that module's share. The two
   count rates must agree within 10% (|ln ratio| ≤ 0.10) under one of two hypotheses: A's line is the original, or
   B's line is.
4. **Same line**: both 2 and 3 hold.

Both conditions are needed: unrelated lines often have similar fluxes (11% of pairs too far apart to share photons
agree within 10%), and the sighting makes chance matches rare. The 10% limit is about twice the 4–6% agreement of the
same sky aperture measured in two 2D spectra.

**Module hint.** When the count rates agree under only one hypothesis, that hypothesis names the original line.

**Trace geometry (optional).** Constant offsets ignore that spectral traces are tilted and curved, and differently so
at different detector positions. With a `[trace]` model ([inputs.md](inputs.md)), every object's trace is known in
every exposure: the detector coordinates along and across the dispersion at each column of its 2D. In an exposure
that A and B share, at column c of A's 2D A's trace is at detector position along_A(c). B's trace reaches the same
detector position at column c_B of B's own 2D, and there it is across_B(c_B) − across_A(c) pixels from A's trace.
So B's light appears in A's 2D at row 15 + across_B(c_B) − across_A(c), with the wavelength of B's column c_B. The
positions are averaged over the shared exposures of each module, as the 2D spectra average their exposures. Steps 1,
4 and 5 then use these positions: for the copy column, the row of each neighbour's or claimant's line image and the
coverage check, and in Step 1 also for the neighbours' continuum profiles and the rows left out of the streak test.

## 9. Step 5 — Decide ownership

1. **Physical lines.** Same-line pairs join lines into groups; chains of pairs join too. The claimants of a group are
   the objects of its lines and of its pairs.
2. **Fits.** For each physical line with two or more claimants, every claimant's line image is fitted alone in every
   claimant's 2D spectrum, with the same freedom as in the cleaning. The fit covers ±8 columns around the line and
   the rows where any claimant's light reaches 2% of its peak (±1 row), after subtracting each row's median 10–30
   columns away.
3. **Comparison.** The advantage of claimant a over claimant b is the mean of χ²(b) − χ²(a) over the 2D spectra in
   which both were fitted. Each 2D spectrum favours its own object; averaging over both objects' spectra cancels this
   bias.
4. **Primary owner.** The claimant whose smallest advantage over the other claimants is largest; that advantage is the
   `margin`. If the module hints of all the physical line's pairs name the same object, that object is the primary
   owner instead.
5. **Status.**
   - `neighbour`: the cleaning gave the line to a neighbour. The primary owner is that neighbour.
   - `ambiguous`: two or more claimants could be fitted.
   - `own`: all other lines. The primary owner is the object itself.
6. **Systems.** An O3+Hb line and the object's other lines within 3 columns of its predicted 4960 and Hβ form a system;
   so do an HeI+Pag line and its Pa-γ. Every line of a system takes the status, primary owner and margin of the
   system's brightest line.

**Why shared lines stay ambiguous.** Three variants that forced one owner per line failed blind visual checks: in most
shared lines the images could not show the owner (16 of 29 and 17 of 28 decided lines looked ambiguous). The primary
owner and the margin rank the claimants; they do not prove ownership.

## 10. Step 6 — Veto artifacts

| Rule | Measure, in the line's own 2D spectrum | Effect |
|---|---|---|
| Pixel | the two brightest pixels of a 7 × 7 box on the trace hold ≥ 80% of the positive S/N² | vetoed (hot pixel or cosmic ray) |
| Boundary | the continuum S/N per column changes by ≥ 50% across the line (median of columns −15 … −5 against +5 … +15; brighter side ≥ 3) | vetoed, unless one redshift explains the line together with another line |
| Edge | the line is within 20 columns of the end of the data | flag only |
| Streak | ≥ 60% of the positive flux in columns ±1 lies outside the object's light rows | flag only |
| Flux loss | calibrated S/N > 10, and the cleaned 2D keeps less than half of the line's LINE2D light | flag only |

Own and ambiguous lines with a veto get the status `vetoed`; flags never change the status. The light rows of an
object are the rows where its line image's profile reaches 10% of its peak, widened by one row. A real line spreads
over 4–6 pixels, so two pixels rarely hold 80% of its signal. Edge and streak are flags only, because a blind check
found real lines among them (6 of 9 and 5 of 8).

**Flux loss.** The finder works on `LINE2D`, so a line can be light that the cleaning then gives to other sources.
A line's light is the sum of (the object's row profile × `WHT2D` × the 2D) over all rows and three columns, at the
column within ±2 of the line's where the cleaned light is largest; `survival` is the cleaned 2D's light over
`LINE2D`'s (0 when `LINE2D` has no positive light there). The flag marks bright lines (calibrated S/N > 10) with
survival below 0.5: what remains after the cleaning removed most of the light. In a blind check of all 40 such lines
in the training and development fields, 27 were junk (13 leftovers of streaks or of large tilted features, 9
misplaced neighbour models leaving positive/negative pairs, 2 weak remainders, 2 without light at the line's column, 1
continuum wiggle), 10 unsure and 3 real. The unsure ones are compact remainders on the trace, which may be a faint
galaxy's own line that coincides with a brighter neighbour's (close pairs at one redshift). The real ones are two
blends just below the threshold and a bright tilted line measured off its peak. None of 500 known [O III] emitters'
lines is flagged. It is a flag, not a veto, because of the unsure and real cases.

## 11. Step 7 — One redshift per object

1. **Lines used.** The lines that the object primarily owns (status own, or ambiguous with the object as primary
   owner). A physical line whose primary owner does not list it is used by its brightest member instead.
2. **Hypotheses.** Each line, taken as each of 21 rest-frame lines, gives a redshift. A hypothesis explains every line
   within 3 columns of one of its predicted lines. A forced detection from Step 3 counts as an explained line: the
   4960 line (`o3_ok`) of an explained 5008, and Pa-γ (`hei_ok`) of an explained He I 10833.
3. **Physical vetoes.** A hypothesis is rejected when it explains 4960 or Hβ but not 5008; when it explains a 5008
   whose 4960 deficit (item 6) is 3σ or more, or whose 4960 fails the copy test of Step 3; or when it explains a pair
   in the wrong brightness order (5008 must be brighter than 4960, [S III] 9533 than 9071, and He I 10833 than Pa-γ).
4. **Solution.** The hypothesis with the most explained lines (at least 2), then the largest summed calibrated S/N.
   The class is the family of the brightest explained line (table below), and the redshift comes from that line. A
   different family that explains the same lines is recorded as `alt_class`.
5. **Chance control.** The solver is rerun with every line except each object's brightest moved by +0.3% and by −0.3%.
   A pair of identities found in the moved data more than a third as often as in the real data needs a third line.
   For example, [O III] 5008 + 4960 occurs 314 times in the data against 4.5 times by chance, while Hα + [N II] or
   Hα + [S II] pairs occur by chance as often as in the data.
6. **One line only.** The 4960 deficit is d = ((1 − 0.3) × A₅₀₀₈ / 2.98 − A₄₉₆₀) / σ, where A are the forced-fit
   amplitudes, σ combines their errors, and 0.3 allows for template mismatch.
   - d < 2 and the line passes the copy test: `O3-compatible single`, with the redshift of [O III] 5008;
   - d ≥ 3: `Ha`, because the line cannot be [O III];
   - otherwise: `single`, without a redshift. This includes lines whose 4960 window lies off the data, where d
     cannot be measured.
7. **Flags.** `class_ambiguous`: the class rests on an ambiguous line. `bright`: F356W brighter than 22.5 mag with an
   O3 or Hα class (a warning).

| Class | Rest-frame lines of the family |
|---|---|
| O3+Hb | Hβ, [O III] 4960, 5008 |
| Ha | He I 5877, [N II] 6550, Hα, [N II] 6585, [S II] 6718, 6733 |
| SIII | [S III] 9071, 9533 |
| HeI+Pag | Pa-δ, He I 10833, Pa-γ |
| Pab | [Fe II] 12570, Pa-β |
| Paa | [Fe II] 16440, Pa-α, Br-δ, H₂ 21218, Br-γ |

## 12. Step 8 — The catalogue

- **lines**: one row per selected line, with its position, S/N values, width, equivalent width, ranker score, cleaning
  decision, forced-fit S/N values, physical line, status, primary owner, margin, claimants, identity, class, vetoes
  and flags.
- **objects**: one row per object with at least one line, with its class, redshift, explained lines, alternative
  class, number of lines per status, and flags.

Both are written as Parquet, CSV and FITS. Every column is described in [outputs.md](outputs.md).

## 13. Validation

- **Reproduction.** Run from the raw inputs on the EIGER and ASPIRE data (26,476 targets), version 0.1 reproduced
  the outputs of the research pipeline exactly, down to the final catalogue (11,159 lines, 8,623 objects). Version
  0.2 adds the copy test (Step 3, item 7), which changes the class of 82 objects, the identities of their lines and
  the status of one line. Version 0.3 places neighbours along curved traces (Step 4, *Trace geometry*) in Steps 1, 4
  and 5 when a trace model is configured; for EIGER and ASPIRE this changes the class of 653 objects.
- **Choice of rules.** Every rule was fixed before scoring, chosen on development fields with known [O III] emitters
  and blind visual checks; the test fields were scored once at the end. In the test fields (204 known emitters),
  compared with the earlier catalogue without Steps 4–7, the number of emitters whose line is kept by the emitter
  itself rose from 176 to 184, and the number classed [O III] from 151 to 175.

## 14. Limitations

- The reference labels are not truth: [O III] 5008 is very likely real, the 4959 line may be undetected, and some
  objects have a single line.
- Most shared lines stay ambiguous.
- Without a trace model, neighbours far along the dispersion are placed at the catalogue row offset, which can be
  wrong by 1–3 rows because the traces curve: for neighbours more than 450 columns away, only 20% of their lines land
  within one row of the prediction.
- The vetoes remove only clear artifacts. In a blind check, about 28% of the kept lines in development fields were
  junk (residuals of bright continua, weak features).
- The method was developed and checked on NIRCam F356W GRISMR data only.

## 15. Running it

| Step | Command: `python -m grism_postproc.` … | Output folder |
|---|---|---|
| all | `run --config CFG --workers N [--ranker] --output-dir OUT` | one subfolder per step |
| 1 | `clean` | `clean/` |
| 2 | `calibrate`, `finder`, `finder --negate` | `calibration/`, `finder/`, `finder_negated/` |
| 3 | `ranker` (optional), `lines` | `ranker/`, `lines/` |
| 4 | `identity` | `identity/` |
| 5 | `ownership` | `ownership/` |
| 6 | `vetoes` | `vetoes/` |
| 7 | `redshift` | `redshift/` |
| 8 | `catalogue` | `catalogue/` |

On the EIGER and ASPIRE data the whole run takes 37 minutes with 14 worker processes, half of it for Step 1.
Installation and configuration are in the [README](../README.md).
