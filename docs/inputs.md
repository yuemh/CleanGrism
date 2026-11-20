# Inputs

The pipeline reads one configuration file (TOML), one object table, and for every object a 2D spectrum and an image
cutout. Nothing else is read: no other catalogue, model or path on any particular machine. The configuration file's
own paths are absolute or relative to the file; the table's file paths are relative to `[paths].data_root` (or
absolute). `config/example.toml` is a commented template.

## Object table

One row per catalogued object of every field that holds targets: the targets themselves and every other object whose
light can reach their 2D spectra (the neighbours, searched within 0.02 deg of a target in the same field). The table
can be Parquet, CSV, FITS or ECSV. `[columns]` maps each name below to a column of your table, so a catalogue made by
another builder is used as it is.

| Pipeline name | Meaning | Default column | Used by |
|---|---|---|---|
| `id` | unique non-negative integer identifier (-1 means "none" in the outputs) | `object_row` | all stages |
| `field` | field identifier; neighbours are searched within the same field | `group_id` | cleaning, identity |
| `ra`, `dec` | position (deg) | `ra`, `dec` | neighbour offsets, stamps |
| `spectrum_2d` | path of the object's 2D spectrum FITS; empty when it has none | `spectrum_2d_path` | all stages |
| `image` | path of the object's image cutout FITS | `image_3band_path` | all stages |
| `target` | true for objects to process; false for neighbours only | `target` | all stages |
| `survey` | group of the line finder's noise calibration (for example the survey) | `dataset` | calibration, finder |
| `mag` | detection-band AB magnitude | `F356W_kron_mag_ab` | cleaning, redshift flag |
| `x`, `y` | position in the detection-band mosaic (pixels) | `F356W_x`, `F356W_y` | line image |
| `background` | local background of the detection band (image units) | `F356W_local_background` | line image |
| `bbox_xmin` ... `bbox_ymax` | segment bounding box (mosaic pixels, max exclusive) | `F356W_bbox_*` | line image |
| `matched` | true when the detection-band measurements exist | `F356W_matched` | line image |

What each column does:

- Neighbours enter the cleaning when they are brighter than 26.5 mag (`mag`) and have a 2D spectrum and an image
  cutout; stars brighter than 16 mag give streak models. Fainter neighbours are ignored.
- The *line image* of an object is the shape an emission line takes in its 2D spectrum: its detection-band light
  inside its catalogue bounding box, background subtracted, resampled to the grism pixels (`images.line_image`).
  An object without a match (`matched` false or a missing value) has no line image, so the finder skips it.
- Optional columns are named in the configuration: `[calibrate].pool` (boolean: targets whose spectra calibrate the
  noise; default all targets), `[ranker].fold` (integer field fold for the ranker), `[ranker].catalogue_features`
  (extra ranker features) and `[catalogue].copy_columns` (copied unchanged into the final objects table, for
  example reference labels; never used by the method).

## 2D spectra

One FITS file per object, with the object's trace on row 15. Every image has 31 rows across the dispersion and 901
columns along it; wavelength increases with column.

- `SPEC2D`: the combined 2D spectrum.
- `LINE2D`: `SPEC2D` minus its continuum (the line-only 2D). Its header gives `WAVE_1` (um at column 0) and `D_WAVE`
  (um per column).
- `WHT2D`: inverse variance of each pixel (0 or NaN where there is no data).
- `STATS`: a table with one row per exposure: `name` (the exposure name, the same in every object's table), `module`
  (`A` or `B`), `x0` and `y0` (the object's detector position in that exposure, pixels), `wave_0` and `wave_1` (the
  wavelength range of that exposure, um).

Module-B exposures disperse in the opposite direction on the sky, so a neighbour's light appears mirrored and on the
other side of the target; the pipeline handles this from `STATS.module`. For a target observed in one module, the
neighbours' positions in its 2D come from the shared exposures' detector positions (`x0`, `y0`), otherwise from the
catalogue positions and the cutout WCS.

## Image cutouts

One FITS file per object holding an image extension named `F356W` (the detection band) with a celestial WCS, centred
on the object. Its pixel scale must equal `CUTOUT_PIX` in `instrument.py` (0.03 arcsec): catalogue offsets measured in
cutout pixels are converted to grism pixels with it. The image units do not matter except that `background` must be
in the same units.

## Streak model (optional)

Step 0 of the cleaning subtracts the diffraction streaks of bright stars with the model named in `[streaks] model`.
The default, `jwst_fans` (`streaks.py`), is the NIRCam model validated on EIGER and ASPIRE; `none` subtracts nothing.
Any function with the interface of `streak_models.py`, `model(t, module, sources, L, w, protected, **options) ->
(streak image, info)`, can be named as `"package.module:function"`, so a new model can be tested and swapped in
without changing the pipeline; `[streaks] options` are passed to it as keyword arguments. The name is checked when
the configuration is read.

```toml
[streaks]
model = "jwst_fans"
```

## Trace model (optional)

Each object's 2D spectrum is cut along its own spectral trace, which is tilted and curved, and differently so at
different detector positions. To place a neighbour's light correctly in a target's 2D (the cleaning, identity and
ownership steps), the pipeline can use every object's trace in every exposure: the detector coordinates along and across
the dispersion at each column of its 2D. These come from one function per instrument in
`src/grism_postproc/trace_models.py`: `model(coefficients, x0, y0, module, wave) -> (along, across)`, evaluated at the
object's direct-image position in each exposure (`STATS` `x0`, `y0`, `module`). The configuration names the model and
the folder of its coefficient files:

```toml
[trace]
model = "nircam_grismr"                    # F. Sun's NIRCam GRISMR polynomials (used for EIGER and ASPIRE)
calibration = "/path/to/FSun_cal"          # DISPL_mod{A,B}_grismR.dat and DISP_F322W2_mod{A,B}_grismR.dat
options = {dispersion_filter = "F322W2"}
```

For another grism, add a model function and its coefficient loader to `trace_models.MODELS`; nothing else changes.
The traces of all objects in one exposure must be in the same detector frame, which is what makes the detector
rotation and the dispersion direction implicit. Without a `[trace]` section the pipeline uses constant offsets
(catalogue positions, or the exposure tables for one-module targets).

`roman_g150` is a placeholder for the Roman WFI G150 grism until its trace model is delivered; that model will be read
by `trace_models.load_roman_g150`. For tests and simulations only, `options = {nominal = true}` gives a straight trace
along detector x with a constant nominal dispersion (`ROMAN_DISPERSION`, 1.085 nm per pixel); without it the
pipeline stops with an explanation. With one roll angle, every `STATS` row has module `A`. The calibration folder must
exist (the configuration's own folder will do) but is not read yet.

## Instrument constants

`src/grism_postproc/instrument.py` holds the constants of the products above, one set per instrument
(`INSTRUMENTS`): `NROW`, `NCOL`, `TRACE_ROW`, `TRACE_ROWS` (the five trace rows of a 1D extraction), `WAVE0` and
`DWAVE` (um), `GRISM_PIX` and `CUTOUT_PIX` (arcsec per pixel), `K_DISP` (2D columns per grism pixel of sky offset
along the dispersion), `K_DISP_MODULE` (2D columns per detector pixel of offset for each module), `ALONG` (the
detector axis of the dispersion), `DEFAULT_MODULE` (the module of every exposure when `STATS` has no `module`
column), `IMAGE_HDU` and the extension names `EXT`, `RESPONSE` (the grism response used to compare fluxes between 2D
spectra; NIRCam: `data/grismr_response.csv`), `LAMBDA_C` and `LSF` (the finder's velocity-width scale and line spread
function) and the neighbour search limits `NEIGHBOUR_BOX`, `DY_MAX` and `MAX_DX`. Every stage reads them at run time.
The method's constants (thresholds, line lists) are at the top of each stage module.

The configuration selects a set; NIRCam F356W GRISMR is the default, so a configuration without `[instrument]` runs
as before. Single values can be overridden by their lower-case names; a `response` path is relative to the
configuration file:

```toml
[instrument]
name = "roman_wfi_g150"            # RomanXYZ coadds: 21 x 1000, trace on row 10, 10 A from 0.9505 um
response = "roman_g150_response.csv"   # module, wavelength_um, relresponse (flux per count rate); not shipped
cutout_pix = 0.1075                # arcsec per pixel of your image cutouts
```

`roman_wfi_g150` reads RomanXYZ's `spec_2d_*_comb.fits` as they are (`SPEC2D`, `LINE2D`, `WHT2D`, `STATS` without a
`module` column: one roll angle, every exposure module A, no mirrored copies; G150 disperses along detector y). Its
image cutouts must have their x axis along increasing wavelength and their y axis along the 2D rows, with a WCS. With
several roll angles, run one configuration per roll on per-roll products. Use `[streaks] model = "none"`: the default
streak model is NIRCam's.

The method was developed and checked on NIRCam F356W GRISMR data. Other filters or instruments need these
constants, the response file and the line sets (`lines.SETS`, `redshift.LIST`) checked, and the checks of
[validation.md](validation.md) repeated.

## Example: EIGER and ASPIRE

`examples/eiger_aspire/prepare_objects.py` builds the object table of the EIGER and ASPIRE data handoff (229,495
objects, 26,476 targets) from its object list and catalogue. With `--splits` and `--noise-exclude` it adds the
production run's ranker folds and noise pool, and with `--ranker-features` the 40 catalogue features of the
production ranker. `examples/eiger_aspire/config.toml` is the production configuration; see the README there.
