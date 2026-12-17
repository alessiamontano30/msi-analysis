"""
Tests for the lipid annotation and lipid class profiles (`msi-stats lipids`).

The synthetic dataset is an average file in the SCiLS format whose m/z are known lipid ions
(computed independently from literature values, with a +2 ppm offset), a 13C isotope peak and
a peak that is not a lipid, for 2 groups x 3 tissues; TG is 4x more abundant in group B.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from msi_stats.lipids import (
    C13_SPACING,
    add_lipid_columns,
    annotate,
    annotation_warnings,
    build_library,
    class_profile,
    species_intensity,
)

# literature monoisotopic m/z
REFERENCE_IONS = {
    ("positive", "PC 34:1", "[M+H]+"): 760.5851,
    ("positive", "PC 34:1", "[M+Na]+"): 782.5670,
    ("positive", "PC 34:1", "[M+K]+"): 798.5410,
    ("positive", "LPC 16:0", "[M+H]+"): 496.3398,
    ("positive", "SM 34:1;O2", "[M+H]+"): 703.5749,
    ("positive", "TG 52:2", "[M+Na]+"): 881.7568,
    ("positive", "PC O-34:1", "[M+H]+"): 746.6058,
    ("positive", "CE 18:1", "[M+Na]+"): 673.5894,
    ("negative", "PE 38:4", "[M-H]-"): 766.5392,
    ("negative", "PI 38:4", "[M-H]-"): 885.5499,
    ("negative", "PS 36:1", "[M-H]-"): 788.5447,
    ("negative", "SHexCer 42:2;O2", "[M-H]-"): 888.6240,
}


def test_library_masses_match_literature():
    libs = {p: build_library(p, chains="all") for p in ("positive", "negative")}
    for (polarity, name, ion), expected in REFERENCE_IONS.items():
        lib = libs[polarity]
        row = lib[(lib["lipid"] == name) & (lib["ion"] == ion)]
        assert len(row) == 1, (name, ion)
        assert abs(row["ion_mz"].iloc[0] - expected) / expected * 1e6 < 0.5, (name, ion)


# molecular formulas of the ether, hydroxylated (;O3) and galactosyl classes
NEW_CLASS_FORMULAS = {
    "PS O-36:1": "C42H82NO9P",       # PS 36:1 C42H80NO10P, one ester -> ether
    "PI O-38:4": "C47H85O12P",
    "PG O-34:0": "C40H81O9P",
    "PA O-36:1": "C39H77O7P",
    "LPS O-18:0": "C24H50NO8P",
    "LPA O-18:0": "C21H45O6P",
    "DG O-34:1": "C37H72O4",
    "MGDG 34:1": "C43H80O10",        # MGDG 16:0/18:1
    "Cer 42:1;O3": "C42H83NO4",      # Cer 42:1;O2 C42H83NO3 plus one OH
    "HexCer 42:1;O3": "C48H93NO9",
    "Hex2Cer 34:1;O3": "C46H87NO14",
    "SM 34:1;O3": "C39H79N2O7P",
    "SHexCer 42:1;O3": "C48H93NO12S",
}


def test_new_classes_formulas():
    lib = build_library("positive", chains="all")
    lib = pd.concat([lib, build_library("negative", chains="all")])
    for name, formula in NEW_CLASS_FORMULAS.items():
        got = set(lib.loc[lib["lipid"] == name, "formula"])
        assert got == {formula}, (name, got)
    assert {"PG O-", "PS O-", "PI O-", "PA O-", "LPS O-", "LPA O-", "DG O-", "MGDG"} <= set(lib["class"])


def test_all_classes_lists_every_class_with_ppm():
    # PC 34:1 [M+H]+ has the same formula as PE 37:1 [M+H]+ (odd chains only with chains="all")
    out, _ = annotate([760.5851], None, build_library("positive", chains="all"), ppm=5.0)
    row = out.iloc[0]
    assert row["n_classes"] >= 2
    parts = dict(p.split(": ", 1) for p in row["all_classes"].split(" | "))
    assert "PC" in parts and "PE" in parts
    assert "PC 34:1 [M+H]+ (" in parts["PC"] and "ppm)" in parts["PC"]
    assert "PE 37:1 [M+H]+ (" in parts["PE"]


def test_library_polarity_rules():
    neg = build_library("negative")
    pos = build_library("positive")
    # neutral glycerolipids and cholesteryl esters don't ionize in negative mode
    assert not neg["class"].isin(["TG", "DG", "CE"]).any()
    # and only as Na+/K+ adducts in positive mode
    assert set(pos.loc[pos["class"] == "TG", "ion"]) == {"[M+Na]+", "[M+K]+"}
    # anionic phospholipids are uncommon ions in positive mode
    assert not pos.loc[pos["class"] == "PS", "common_ion"].any()
    assert (build_library("positive", chains="even")["total_carbons"] % 2 == 0).all()


def test_library_keeps_realistic_unsaturation():
    names = set(build_library("positive")["lipid"])
    assert {"PC 38:6", "PC 36:4", "TG 52:2", "TG 54:6", "SM 34:1;O2", "LPC 22:6"} <= names
    # more double bonds than chains of that length carry (16:1, 18:3, 20:5, 22:6)
    assert not {"TG 50:12", "PC 32:8", "LPC 16:2", "LPC 18:4"} & names


def _ppm_shift(mz: float, ppm: float = 2.0) -> float:
    return mz * (1 + ppm * 1e-6)


PEAKS = [  # (m/z, label, intensity in group A, intensity in group B)
    (_ppm_shift(760.5851), "PC 34:1 H", 100.0, 100.0),
    (_ppm_shift(760.5851 + C13_SPACING), "PC 34:1 13C", 45.0, 45.0),
    (_ppm_shift(782.5670), "PC 34:1 Na", 30.0, 30.0),
    (_ppm_shift(798.5410), "PC 34:1 K", 20.0, 20.0),
    (_ppm_shift(786.6007), "PC 36:2 H", 60.0, 60.0),
    (_ppm_shift(703.5749), "SM 34:1 H", 40.0, 40.0),
    (_ppm_shift(496.3398), "LPC 16:0 H", 25.0, 25.0),
    (_ppm_shift(881.7568), "TG 52:2 Na", 20.0, 80.0),
    (759.0420, "not a lipid", 50.0, 50.0),
]


def write_lipid_dataset(base: Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    regions = ["A_1", "A_2", "A_3", "B_1", "B_2", "B_3"]
    cols = [f"Average intensity (Peak Area) - {r} - Total Ion Count" for r in regions]
    lines = ["# synthetic average", "m/z;Interval Width (+/- Da);Color;Name;" + ";".join(cols)]
    for mz, _, a, b in sorted(PEAKS):
        values = [a if r.startswith("A") else b for r in regions]
        values = [v * rng.uniform(0.97, 1.03) for v in values]
        lines.append(f"{mz:.5f};0.002;#000000;;" + ";".join(f"{v:.4f}" for v in values))
    (base / "avg.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cfg = {"region_files": {r: f"{r}-Total Ion Count.csv" for r in regions}, "average_file": "avg.csv",
           "polarity": "positive"}
    config = base / "cfg.json"
    config.write_text(json.dumps(cfg), encoding="utf-8")
    return config


def _annotate_peaks():
    mz = np.array([p[0] for p in PEAKS])
    inten = np.array([p[2] for p in PEAKS])
    return annotate(mz, inten, build_library("positive"), ppm=5.0)


def test_annotation_finds_known_lipids_and_flags():
    annot, cand = _annotate_peaks()
    by_label = dict(zip([p[1] for p in PEAKS], annot.to_dict("records")))
    assert by_label["PC 34:1 H"]["lipid"] == "PC 34:1"
    assert by_label["PC 34:1 H"]["ion"] == "[M+H]+"
    assert abs(by_label["PC 34:1 H"]["ppm_error"] - 2.0) < 0.3
    assert by_label["PC 34:1 Na"]["lipid"] == "PC 34:1"
    assert by_label["TG 52:2 Na"]["lipid"] == "TG 52:2"
    assert by_label["SM 34:1 H"]["lipid"] == "SM 34:1;O2"
    assert by_label["not a lipid"]["n_candidates"] == 0
    assert "several_ions" in by_label["PC 34:1 H"]["flags"]
    # the 13C peak of PC 34:1 is flagged and kept out of the profiles
    iso = by_label["PC 34:1 13C"]
    assert iso["n_candidates"] == 0 or "possible_isotope" in iso["flags"]
    assert not iso["used_in_profiles"]
    assert set(cand["rank"]) >= {1}


def test_class_profile_shares_and_weighted_indices():
    annot, _ = _annotate_peaks()
    intens = pd.DataFrame({"r1": [p[2] for p in PEAKS], "r2": [p[3] for p in PEAKS]})
    prof = class_profile(species_intensity(annot, intens))
    np.testing.assert_allclose(prof["share"].sum(axis=0), 100.0)
    # PC: 150 of PC 34:1 (all ions summed) and 60 of PC 36:2
    pc = (34 * 150 + 36 * 60) / 210
    assert prof["mean_carbons"].loc["PC", "r1"] == pytest.approx(pc)
    assert prof["mean_double_bonds"].loc["PC", "r1"] == pytest.approx((1 * 150 + 2 * 60) / 210)
    assert prof["share"].loc["TG", "r2"] > prof["share"].loc["TG", "r1"]


def test_add_lipid_columns_matches_rounded_mz():
    annot, _ = _annotate_peaks()
    table = pd.DataFrame({"mz": [round(PEAKS[0][0], 3), 1234.5], "x": [1, 2]})
    out = add_lipid_columns(table, annot)
    assert out.loc[0, "lipid"] == "PC 34:1"
    assert pd.isna(out.loc[1, "lipid"])  # None with pandas 2, NaN with pandas 3


def test_warnings_for_non_lipid_mass_defect():
    mz = np.linspace(600.03, 900.13, 40)
    mz = np.floor(mz) + 0.08  # mass defect 0.08, unlike lipids
    warnings = annotation_warnings(mz, 1, 5.0, pd.Series(np.full(40, 0.1)))
    text = " ".join(warnings)
    assert "mass defect" in text and "wide" in text
    assert annotation_warnings(mz, 30, 5.0, None) == []


def test_lipids_command_end_to_end(tmp_path):
    config = write_lipid_dataset(tmp_path)
    annotate_me = tmp_path / "markers.csv"
    pd.DataFrame({"mz": [round(PEAKS[-2][0], 3)], "log2fc": [2.0]}).to_csv(annotate_me, index=False)
    res = subprocess.run(
        [sys.executable, "-m", "msi_stats.cli", "lipids", "--basedir", str(tmp_path), "--config", str(config),
         "--outdir", "out", "--annotate-table", str(annotate_me)],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    tables = tmp_path / "out" / "tables"
    for name in ["lipid_annotation.csv", "lipid_annotation_all_candidates.csv",
                 "lipid_class_share_per_region.csv", "lipid_class_group_tests.csv",
                 "lipid_class_share_per_sample.csv", "markers_lipids.csv"]:
        assert (tables / name).exists(), name
    for name in ["lipid_annotation_summary.svg", "lipid_class_share_per_region.svg",
                 "lipid_class_share_per_group.svg", "lipid_class_share_by_group.svg"]:
        assert (tmp_path / "out" / "figures" / name).exists(), name
    tests = pd.read_csv(tables / "lipid_class_group_tests.csv")
    tg = tests[(tests["family"] == "class share (%)") & (tests["class"] == "TG")].iloc[0]
    assert tg["q_value"] < 0.05
    assert tg["mean_B"] > tg["mean_A"]
    assert pd.read_csv(tables / "markers_lipids.csv").loc[0, "lipid"] == "TG 52:2"


def test_lipids_command_skips_group_part_with_one_group(tmp_path):
    config = write_lipid_dataset(tmp_path)
    cfg = json.loads(config.read_text())
    cfg["groups"] = {r: "all" for r in cfg["region_files"]}
    config.write_text(json.dumps(cfg))
    res = subprocess.run(
        [sys.executable, "-m", "msi_stats.cli", "lipids", "--basedir", str(tmp_path), "--config", str(config),
         "--outdir", "out"],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "skipped" in res.stdout
    assert (tmp_path / "out" / "tables" / "lipid_class_share_per_region.csv").exists()
    assert not (tmp_path / "out" / "tables" / "lipid_class_group_tests.csv").exists()
