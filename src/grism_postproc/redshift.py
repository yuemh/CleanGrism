"""One redshift for all of an object's lines: line identities, class and redshift of every object.

1. Lines: those an object primarily owns (own or ambiguous lines whose primary owner is the object; ownership.py),
   with the line list's forced fits at each line (lines.py: [O III] 5008 / 4960 / H-beta amplitudes and errors, the
   [O III] doublet test o3_ok and the He I 10833 / Pa-gamma pair test hei_ok). A physical line whose primary owner has
   no line of its own there is used by its brightest member instead, so that every physical line is classified once.
2. Hypotheses: every line as every LIST line, z = observed / rest - 1. A hypothesis explains the object's lines that
   lie within TOL columns of a LIST line at z (each LIST line takes the nearest one). A forced detection counts as an
   explained line when it is the doublet partner of an explained line: the 4960 of an explained 5008 (o3_ok), Pa-gamma
   of an explained He I 10833 (hei_ok).
3. Vetoes (fixed physics): an explained 4960 or H-beta needs 5008 explained; an explained 5008 needs its 4960 deficit
   below VETO sigma and a 4960 that passes the copy test of lines.py (o3_consistent: measurable, not brighter than
   5008, and the same 2D shape); 5008 brighter than 4960, [S III] 9533 than 9071 and He I 10833 than Pa-gamma
   (calibrated S/N).
4. Solution: the hypothesis that explains the most lines (two or more), then the largest summed calibrated S/N; a
   hypothesis of another family explaining the same lines makes the solution degenerate (alt_class). Class: the
   FAMILY of the brightest explained line, z from that line.
5. Without a solution, the single-line policy on the brightest line: 4960 deficit below COMPATIBLE sigma and
   o3_consistent -> O3-compatible single (z of [O III] 5008); deficit at least VETO sigma -> Ha (by elimination); else
   single. Deficit = ((1 - RATIO_SYS) x 5008 / 2.98 - 4960) / statistical error: the 4960 may fall RATIO_SYS short of
   its expectation for free (bright lines leave template-mismatch residuals). The deficit is NaN (so the line is
   single) when the 4960 window cannot be measured (o3_testable false).
6. Chance control: the same solver with every line except each object's brightest moved by a factor in CONTROL (forced
   detections not counted). A pair of identities (the two LIST lines of a two-line solution) found in the control more
   than one third as often as in the data needs a third explained line.
7. Flags: ambiguous (an explained line is ambiguous), bright (detection band brighter than BRIGHT mag for O3 and
   H-alpha classes; a warning, not a veto).
Ported from explore/line_scenarios/redshift.py (v3) with the same arithmetic. Input: ownership.py lines.parquet (or
vetoes.py lines.parquet, whose vetoed lines are left out). Writes objects.parquet, lines.parquet (the input lines with
the identity and class of their object's solution; line_class none for lines in no solution) and control.json (pairs
and counts) into a new --output-dir. Run as python -m grism_postproc.redshift.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, memory
from . import instrument as inst

TOL = 3.0                 # columns between an observed line and a predicted one
VETO, COMPATIBLE = 3.0, 2.0   # sigma: 4960 deficit that excludes [O III]; below which a single line is O3-compatible
O3_RATIO, RATIO_SYS = 1 / 2.98, 0.3   # [O III] 4960 / 5008; systematic share of the expected 4960 (lines.py)
BRIGHT = 22.5             # detection-band AB mag below which O3 and H-alpha classes are flagged
CONTROL = (1.003, 0.997)  # factors moving all but the brightest line in the chance control
LIST = {"Hb": 4862.68, "O3_4960": 4960.30, "O3_5008": 5008.24, "HeI_5877": 5877.25, "N2_6550": 6549.86,
        "Ha": 6564.61, "N2_6585": 6585.27, "S2_6718": 6718.29, "S2_6733": 6732.67, "S3_9071": 9071.1,
        "S3_9533": 9533.2, "Pad": 10052.1, "HeI_10833": 10833.3, "Pag": 10941.1, "Fe2_12570": 12570.2,
        "Pab": 12821.6, "Fe2_16440": 16440.0, "Paa": 18756.1, "Brd": 19450.9, "H2_21218": 21218.3,
        "Brg": 21661.2}       # vacuum rest wavelengths (A)
FAMILY = {"Hb": "O3+Hb", "O3_4960": "O3+Hb", "O3_5008": "O3+Hb", "HeI_5877": "Ha", "N2_6550": "Ha", "Ha": "Ha",
          "N2_6585": "Ha", "S2_6718": "Ha", "S2_6733": "Ha", "S3_9071": "SIII", "S3_9533": "SIII", "Pad": "HeI+Pag",
          "HeI_10833": "HeI+Pag", "Pag": "HeI+Pag", "Fe2_12570": "Pab", "Pab": "Pab", "Fe2_16440": "Paa",
          "Paa": "Paa", "Brd": "Paa", "H2_21218": "Paa", "Brg": "Paa"}
BRIGHTER = (("O3_5008", "O3_4960"), ("S3_9533", "S3_9071"), ("HeI_10833", "Pag"))


def deficit(a):
    """4960 deficit (sigma) of each line taken as [O III] 5008, from its forced amplitudes (NaN when the 4960 window
    cannot be measured)."""
    err = np.sqrt(a.O3_err1 ** 2 + (O3_RATIO * a.O3_err0) ** 2)
    return (((1 - RATIO_SYS) * O3_RATIO * a.O3_amp0 - a.O3_amp1) / err).where(a.o3_testable.astype(bool))


def explain(x, z):
    """{LIST name: index of the object line it explains} at redshift z, for line columns x."""
    out, used = {}, set()
    for name, rest in LIST.items():
        d = np.abs(x - (rest * (1 + z) - inst.WAVE0_A) / inst.DWAVE_A)
        k = int(np.argmin(d))
        if d[k] <= TOL and k not in used:
            out[name] = k
            used.add(k)
    return out


def pair(e):
    """Identity pair of a two-line solution (sorted LIST names)."""
    return ";".join(sorted(e))


def solve(g, forced, need3):
    """Best hypothesis of one object's lines g (sorted by calibrated S/N, brightest first): (explained {name: index},
    z, class, alt class, forced count) or None."""
    x, s = g.column.to_numpy(), g.cal_snr.to_numpy()
    cands = []
    for i in range(len(g)):
        for name, rest in LIST.items():
            z = g.wavelength_a.iloc[i] / rest - 1
            if z < 0:
                continue
            e = explain(x, z)
            if ("O3_4960" in e or "Hb" in e) and "O3_5008" not in e:
                continue
            if "O3_5008" in e and (g.deficit.iloc[e["O3_5008"]] >= VETO or not g.o3_consistent.iloc[e["O3_5008"]]):
                continue
            if any(a in e and b in e and s[e[a]] <= s[e[b]] for a, b in BRIGHTER):
                continue
            nf = 0
            if forced:
                nf += "O3_5008" in e and "O3_4960" not in e and bool(g.o3_ok.iloc[e["O3_5008"]])
                nf += "HeI_10833" in e and "Pag" not in e and bool(g.hei_ok.iloc[e["HeI_10833"]])
            lead = min(e, key=lambda n: e[n])                       # brightest explained line (g is sorted)
            cls = FAMILY[lead]
            n = len(e) + nf
            if n < 2 or (n == 2 and nf == 0 and pair(e) in need3):
                continue
            cands.append(((n, s[list(e.values())].sum()), e, g.wavelength_a.iloc[e[lead]] / LIST[lead] - 1, cls, nf))
    if not cands:
        return None
    best = max(cands, key=lambda c: c[0])
    alt = [c[3] for c in cands if set(c[1].values()) == set(best[1].values()) and c[3] != best[3]]
    return best[1], best[2], best[3], alt[0] if alt else None, best[4]


def classify_objects(L, forced=True, need3=(), shift=None):
    """Per object: class, z and explained lines (solution or single-line policy); and the identity of each line."""
    rows, idents = [], []
    for t, g in L.groupby("id", sort=False):
        g = g.sort_values("cal_snr", ascending=False)
        if shift is not None:
            g = g.copy()
            g.iloc[1:, g.columns.get_loc("wavelength_a")] *= shift
            g.iloc[1:, g.columns.get_loc("column")] = (g.wavelength_a.iloc[1:] - inst.WAVE0_A) / inst.DWAVE_A
        sol = solve(g, forced, need3)
        b = g.iloc[0]
        if sol is not None:
            e, z, cls, alt, nf = sol
            rows.append(dict(id=t, best_class=cls, z=round(z, 4), n_explained=len(e) + nf, n_forced=nf,
                             alt_class=alt, class_line_wavelength_a=g.wavelength_a.iloc[min(e.values())],
                             explained=";".join(n for n, _ in sorted(e.items(), key=lambda i: i[1])), pair=pair(e),
                             ambiguous=bool((g.status.iloc[list(e.values())] == "ambiguous").any())))
            idents += [(g.line_id.iloc[k], n, cls) for n, k in e.items()]
            continue
        d = b.deficit
        cls = ("O3-compatible single" if d < COMPATIBLE and b.o3_consistent else "Ha" if d >= VETO else "single")
        z = b.wavelength_a / (LIST["O3_5008"] if cls.startswith("O3") else LIST["Ha"]) - 1
        rows.append(dict(id=t, best_class=cls, z=round(z, 4) if cls != "single" else np.nan, n_explained=1,
                         n_forced=0, alt_class=None, class_line_wavelength_a=b.wavelength_a,
                         explained="O3_5008" if cls.startswith("O3") else "Ha" if cls == "Ha" else "",
                         ambiguous=b.status == "ambiguous"))
        idents.append((b.line_id, rows[-1]["explained"], cls))
    return pd.DataFrame(rows), pd.DataFrame(idents, columns=["line_id", "identity", "line_class"])


def redshifts(lines, mags):
    """(objects, lines with identity and line_class, control) of the lines; mags: detection-band mag by id."""
    L = lines.assign(deficit=deficit(lines))
    K = L[L.status.isin(["own", "ambiguous"])]
    has = (K.primary == K.id).groupby(K.pline).any()
    stand_in = K[K.pline.isin(has.index[~has])].sort_values("cal_snr", ascending=False).drop_duplicates("pline")
    P = pd.concat([K[K.primary == K.id], stand_in])
    two = lambda O: O[O.n_explained == 2].pair                       # noqa: E731 (two-line solutions)
    real2 = two(classify_objects(P, forced=False)[0]).value_counts()
    ctrl2 = pd.concat([two(classify_objects(P, forced=False, shift=f)[0]) for f in CONTROL]).value_counts()
    fam = real2.index.union(ctrl2.index)
    real2, ctrl2 = real2.reindex(fam, fill_value=0), ctrl2.reindex(fam, fill_value=0) / len(CONTROL)
    need3 = sorted(f for f in fam if ctrl2[f] > real2[f] / 3)
    O, ident = classify_objects(P, need3=tuple(need3))
    O["bright"] = O.best_class.isin(["O3+Hb", "O3-compatible single", "Ha"]) & (
        mags.reindex(O.id).to_numpy() < BRIGHT)
    O["class_line_status"] = np.where(O.ambiguous, "ambiguous", "own")
    out = lines.drop(columns=["line_class"]).merge(ident, on="line_id", how="left")
    out["line_class"] = out.line_class.fillna("none")
    control = {"real_two_line": real2.to_dict(), "control_two_line_mean": ctrl2.round(1).to_dict(), "need_three": need3}
    return O, out, control


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--lines", type=Path, required=True, help="ownership.py or vetoes.py lines.parquet")
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.output_dir.exists():
        print(f"refusing to overwrite {a.output_dir}", file=sys.stderr)
        return 1
    memory.guard(config.load(a.config)["run"]["max_memory_gb"])
    _, obj = config.setup(a.config)
    O, out, control = redshifts(pd.read_parquet(a.lines), obj.mag)
    a.output_dir.mkdir(parents=True)
    O.to_parquet(a.output_dir / "objects.parquet", index=False)
    out.to_parquet(a.output_dir / "lines.parquet", index=False)
    (a.output_dir / "control.json").write_text(json.dumps(control, indent=1))
    print("need three lines:", control["need_three"], " classes:", O.best_class.value_counts().to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
