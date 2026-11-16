# Notes for coding agents

- Start with README.md, then docs/postprocessing.md (the method, step by step) and docs/inputs.md (the data
  contract). Each module's docstring gives its method as numbered steps; its constants are at the top of the module.
- To apply the pipeline to new data: write an object table and a configuration (config/example.toml) that maps its
  column names, check the constants of `src/grism_postproc/instrument.py` against the data, then run
  `python -m grism_postproc.run --config CFG --workers N --output-dir NEW_DIR`. Try `--ids` on a few targets first.
- Tests: `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python -m pytest -q` (about 30 s; no external data needed).
- Every command writes into a new output folder and refuses to overwrite one. Never commit data or run outputs
  (FITS, Parquet, NumPy files); the repository holds code, configuration and documentation only.
- The rules reproduce a validated catalogue (docs/validation.md). Changing a rule or a constant changes the science:
  compare a run before and after the change, record the difference, and update the docs.
