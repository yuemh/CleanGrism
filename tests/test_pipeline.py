"""End-to-end run of the whole pipeline (without the ranker) on the synthetic field of synthetic.py."""
import pandas as pd

import synthetic
from grism_postproc import run


def test_synthetic_field(tmp_path):
    cfg, truth = synthetic.make(tmp_path)
    assert run.main(["--config", str(cfg), "--workers", "2", "--output-dir", str(tmp_path / "out")]) == 0
    cat = tmp_path / "out/catalogue"
    assert all((cat / f"{t}.{e}").exists() for t in ("lines", "objects") for e in ("parquet", "csv", "fits"))
    L, O = pd.read_parquet(cat / "lines.parquet"), pd.read_parquet(cat / "objects.parquet").set_index("objid")
    # the emitter's [O III] 5008 line is found at its column, and the emitter is classed O3+Hb at its redshift
    e = L[(L.objid == truth["emitter"]) & ((L.column - truth["column_5008"]).abs() <= 2)]
    assert len(e) == 1 and e.cal_snr.iloc[0] > 5 and e.identity.iloc[0] == "O3_5008"
    assert O.loc[truth["emitter"], "best_class"] == "O3+Hb" and abs(O.loc[truth["emitter"], "z"] - truth["z"]) < 0.002
    # the neighbour's 2D holds copies of the emitter's lines: they share its physical lines, with the emitter as
    # primary owner, and the neighbour gets no class from them
    n = L[L.objid == truth["neighbour"]]
    assert len(n) > 0 and (n.line_status == "ambiguous").all() and (n.primary == truth["emitter"]).all()
    assert set(n.pline) <= set(L[L.objid == truth["emitter"]].pline)
    assert O.loc[truth["neighbour"], "best_class"] == "none"
    # column names from the configuration: the table's id name, a renamed column and a copied column
    assert O.loc[truth["emitter"], "note"] == "E" and "line_status" in L and "status" not in L
