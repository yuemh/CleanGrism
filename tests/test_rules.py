"""Rules of the ownership and redshift stages on small hand-made inputs."""
import numpy as np
import pandas as pd

from grism_postproc import identity, ownership, redshift, vetoes


def test_physical_lines_join_same_line_pairs():
    lines = pd.DataFrame({"id": [1, 2, 3], "line_id": [11, 21, 31], "column": [100.0, 140.0, 500.0]})
    links = pd.DataFrame({"line_id": [11, 21], "u": [2, 1], "x_u": [139.0, 101.0]})
    pline, merged = ownership.physical_lines(lines, links)
    assert pline[11] == pline[21] != pline[31]
    # each claimant keeps the first column seen for it: object 2's from the pair (its copy column)
    assert merged[pline[11]] == {1: 100.0, 2: 139.0} and merged[pline[31]] == {3: 500.0}


def test_primary_owner_wins_its_worst_comparison():
    # claimant 1 fits better than 2 by 30 in frame 1 and by 10 in frame 2; 3 is fitted only in frame 1, worse by 50
    fits = pd.DataFrame({"pline": 7, "frame": [1, 1, 1, 2, 2], "claimant": [1, 2, 3, 1, 2],
                         "chi2": [100.0, 130.0, 150.0, 200.0, 210.0]})
    o = ownership.decide(fits, {7: {1: 0.0, 2: 0.0, 3: 0.0}}).iloc[0]
    assert o.primary == 1 and o.rival == 2 and o.margin == 20.0 and o.frames == 2


def test_module_hints_name_the_original():
    hints = pd.DataFrame({"line_id": [11, 21], "t": [1, 2], "u": [2, 1], "hint": ["t", "u"]})
    assert ownership.module_owners(hints, {11: 11, 21: 11}) == {11: 1}


def lines_of(cols, snr, deficit=0.0, consistent=True):
    """One object's lines at the given columns (calibrated S/N snr), own and primarily owned."""
    wave = 31005.0 + 10.0 * np.asarray(cols, float)
    return pd.DataFrame({"id": 5, "line_id": 50 + np.arange(len(cols)), "column": cols, "wavelength_a": wave,
                         "cal_snr": snr, "status": "own", "primary": 5, "pline": 50 + np.arange(len(cols)),
                         "line_class": "single", "deficit": deficit, "o3_ok": False, "hei_ok": False,
                         "o3_consistent": consistent})


def test_redshift_of_an_oiii_doublet():
    z = 6.0
    cols = [(w * (1 + z) - 31005.0) / 10.0 for w in (5008.24, 4960.30)]
    O, ident = redshift.classify_objects(lines_of(cols, [20.0, 7.0]))
    assert O.best_class.iloc[0] == "O3+Hb" and abs(O.z.iloc[0] - z) < 1e-3
    assert set(ident.identity) == {"O3_5008", "O3_4960"}


def test_inconsistent_4960_rules_out_oiii():
    # the 4960 window fails the copy test: neither the doublet nor a single [O III] line is accepted
    z = 6.0
    cols = [(w * (1 + z) - 31005.0) / 10.0 for w in (5008.24, 4960.30)]
    O, _ = redshift.classify_objects(lines_of(cols, [20.0, 7.0], consistent=False))
    assert O.best_class.iloc[0] != "O3+Hb"
    assert redshift.classify_objects(lines_of([400.0], [10.0], deficit=1.0, consistent=False))[0].best_class.iloc[0] \
        == "single"


def test_single_line_policy():
    assert redshift.classify_objects(lines_of([400.0], [10.0], deficit=1.0))[0].best_class.iloc[0] == \
        "O3-compatible single"
    assert redshift.classify_objects(lines_of([400.0], [10.0], deficit=4.0))[0].best_class.iloc[0] == "Ha"
    assert redshift.classify_objects(lines_of([400.0], [10.0], deficit=2.5))[0].best_class.iloc[0] == "single"


def test_count_rate_conversion_of_a_copy():
    # in a 2D with both modules, a module-A copy carries the module-A share of the exposures
    full, copy = identity.conv(0.25, 400.0), identity.conv(0.25, 400.0, "A")
    assert 0 < copy < full and np.isclose(copy, 0.25 * identity.conv(1.0, 400.0))


def test_flux_loss_survival():
    # a line at column 30; the cleaned 2D keeps all, 30% or none of it, or LINE2D holds no positive light there
    rows = np.arange(31)
    prof, w = np.exp(-0.5 * ((rows - 15) / 2.0) ** 2), np.ones((31, 60))
    line2d = np.zeros((31, 60))
    line2d[12:19, 29:32] = 1.0
    full = vetoes.light(line2d, w, prof)
    assert vetoes.survival(full, full, 30) == 1.0
    assert abs(vetoes.survival(vetoes.light(0.3 * line2d, w, prof), full, 30) - 0.3) < 1e-12
    assert vetoes.survival(vetoes.light(0.0 * line2d, w, prof), full, 30) == 0.0
    assert vetoes.survival(full, vetoes.light(-line2d, w, prof), 30) == 0.0
    # the line's column is searched within LOSS_SHIFT: a line 2 columns off is still found whole
    assert vetoes.survival(full, full, 32) == 1.0
