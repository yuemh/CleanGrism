# EIGER and ASPIRE example

The production line catalogue of the EIGER and ASPIRE NIRCam F356W grism data (229,495 catalogued objects, 26,476
targets) was made with this package's methods. To rebuild it:

1. Build the object table from the two data handoffs (`eiger_aspire_229495_full_handoff_v1`: every object with its 2D
   spectrum, image cutout and catalogue; `eiger_aspire_26476_full_handoff_v1`: the target sample):

   ```bash
   python examples/eiger_aspire/prepare_objects.py \
       --all-objects /data/eiger_aspire_229495_full_handoff_v1 \
       --sample /data/eiger_aspire_26476_full_handoff_v1 \
       --ranker-features \
       --splits /data/runs/reference_v1/reference_logits.parquet \
       --noise-exclude known_emitters.csv \
       --output-dir /data/eiger_aspire_objects
   ```

   `--ranker-features` reads the sample handoff's `analysis/load_dataset.py` (40 catalogue features of the ranker).
   `--splits` gives the field split of the production run: the training fields' folds 0-3 (`ranker_fold`) and -1 for
   the development and test fields, which are scored but never used as the ranker's context. The noise pool
   (`noise_pool`) is the training-field targets without the objects listed in `--noise-exclude`. Production left out
   the known emitters with a redshift (851 objects), so that real lines do not inflate the noise scale; that list is
   derived from the survey's labels and is not part of this repository. Without it the noise scale changes slightly,
   and so do the calibrated S/N values near the selection threshold.

2. Set `[paths]` in `config.toml` here, then run the whole pipeline with the ranker (torch and tabicl installed):

   ```bash
   python -m grism_postproc.run --config examples/eiger_aspire/config.toml --ranker --workers 10 \
       --output-dir /data/runs/catalogue
   ```

docs/validation.md lists the checks against the production outputs and the running times.
