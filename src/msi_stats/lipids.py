"""
Putative lipid annotation of the m/z values by exact mass, and lipid class profiling at two
levels: per region (descriptive) and per experimental group with one observation per tissue
(inferential, like `sample-level`).

1. Annotation (MS1 only, sum-composition level)
   A lipid library is generated from chemical formulas, not downloaded: for each class
   (PC, PE, PS, PI, PG, PA and their lyso and ether forms; SM, Cer, HexCer, Hex2Cer and
   SHexCer, both ;O2 and hydroxylated ;O3; MG, DG, DG O-, TG, MGDG, CE, CAR, FA) every sum
   composition "C:DB" in a plausible range is built, with the adducts that class forms in
   MALDI in the chosen polarity:
       positive: [M+H]+, [M+Na]+, [M+K]+  (neutral lipids MG/DG/TG/MGDG/CE mainly as Na+/K+)
       negative: [M-H]-, [M+Cl]-
   Each class lists which of its ions are common and which are possible but uncommon (e.g.
   PS in positive mode); ions a class does not form are not considered. Every m/z of the
   average file is matched to the library within --ppm (default 20 ppm, suited to
   MALDI-TOF); candidates are ranked common ion first, then by how many other m/z the same species also matches (e.g. PC 34:1
   seen as [M+H]+ and [M+K]+: this settles the Na+/H+ ambiguity, PC 34:1 [M+Na]+ and PC 36:4
   [M+H]+ being 3 ppm apart), then by absolute ppm error; the first is reported as the top
   candidate, with every candidate listed: `all_classes` groups them by class (each with its
   ppm error), `all_candidates` lists them in rank order. Names follow the LIPID MAPS shorthand for sum
   compositions (PC 34:1, PC O-34:1, SM 34:1;O2, TG 52:2).

   These are PUTATIVE annotations: an exact mass cannot tell isomers apart (PC 34:1 is also
   PE 37:1, PC O-34:2 is also PC P-34:1, and the chains of PC 34:1 could be 16:0/18:1 or
   18:0/16:1), and it cannot rule out a non-lipid with the same mass. Flags help to judge each
   annotation:
       several_candidates   more than one library entry within the tolerance
       several_classes      candidates from different classes
       uncommon_ion         the top candidate is an uncommon ion for its class
       possible_isotope     another m/z 1.00336 Da lower (13C) is more intense in the average
                            spectrum, so this peak may be its isotope rather than a lipid
       several_ions         the same species is the top candidate of more than one m/z (e.g.
                            [M+H]+ and [M+Na]+); supports the annotation, and its intensities
                            are summed in the profiles
   With --chains even (default) only even total carbon numbers are generated, as in most
   mammalian tissue lipids; --chains all also generates odd ones (more candidates per m/z).

2. Per-region lipid profile (descriptive)
   From the average file's mean intensity per region: for each region, the share of the
   annotated lipid signal carried by each class, and for each class the intensity-weighted
   mean total carbons and double bonds and the share of species with 0, 1, 2-3 or >= 4 double
   bonds. Only top candidates are used, m/z flagged possible_isotope are left out, and each
   m/z counts for one class. No p-values: regions of the same section are not independent
   samples (see `sample-level`).

3. Per-group lipid profile (inferential, one observation per tissue)
   With experimental groups (config "groups", or the region name up to its last underscore,
   as in `sample-level`; at least 2 groups and 2 tissues per group), each tissue's class
   abundance (log2 of the summed intensity), class share (%) and mean double bonds per class
   are compared between groups: one-way ANOVA (t-test with 2 groups) + Benjamini-Hochberg FDR
   within each family of tests, with eta² as effect size. Skipped, with a message, when the
   groups don't allow it.

4. Optionally (--annotate-table, repeatable) the lipid columns are added to other tables with
   an 'mz' column, e.g. the characterizing analytes, and saved as <name>_lipids.csv.

Polarity and tolerance: --polarity / --ppm, or "polarity" / "ppm" in the config (command-line
values win). Without either, positive mode is assumed and said so.

Usage:
    msi-stats lipids --config msi_config.json --polarity positive
    msi-stats lipids --polarity negative --ppm 3 --outdir lipids_output
    msi-stats lipids --annotate-table pca_output/tables/characterizing_analytes_stepwise.csv

Requires: pandas, numpy, scipy, statsmodels, matplotlib, seaborn.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests

from .analysis import load_average_file, load_run_config, region_palette

# ----------------------------------------------------------------------------
# Masses
# ----------------------------------------------------------------------------

ELEMENT_MASS = {
    "C": 12.0,
    "H": 1.00782503207,
    "N": 14.0030740048,
    "O": 15.99491461956,
    "P": 30.97376163,
    "S": 31.97207100,
}
ELECTRON = 0.00054857990946
PROTON = ELEMENT_MASS["H"] - ELECTRON
C13_SPACING = 1.0033548378  # 13C - 12C

ADDUCT_SHIFT = {
    "[M+H]+": PROTON,
    "[M+Na]+": 22.9897692809 - ELECTRON,
    "[M+K]+": 38.9637064864 - ELECTRON,
    "[M-H]-": -PROTON,
    "[M+Cl]-": 34.968852682 + ELECTRON,
    "[M+HCOO]-": ELEMENT_MASS["H"] + ELEMENT_MASS["C"] + 2 * ELEMENT_MASS["O"] + ELECTRON,
}
DEFAULT_ADDUCTS = {
    "positive": ["[M+H]+", "[M+Na]+", "[M+K]+"],
    "negative": ["[M-H]-", "[M+Cl]-"],
}
DEFAULT_PPM = 20.0

# ----------------------------------------------------------------------------
# Lipid classes
# ----------------------------------------------------------------------------
# Formula of a species with n total chain carbons and d total double bonds:
#   C = n + c0, H = 2n - 2d + h0, plus fixed N, O, P, S.
# Checked against known species in the tests (PC 34:1 = C42H82NO8P, TG 52:2 = C55H102O6, ...).


@dataclass(frozen=True)
class LipidClass:
    name: str
    category: str
    main_class: str
    c0: int
    h0: int
    n: int = 0
    o: int = 0
    p: int = 0
    s: int = 0
    n_range: tuple[int, int] = (26, 44)
    max_db: int = 12
    name_suffix: str = ""          # ";O2" for sphingolipids
    ether: bool = False            # name "PC O-34:1"
    n_chains: int = 2              # radyl chains (sphingoid base counted as a chain)
    pos_common: tuple[str, ...] = ()
    pos_uncommon: tuple[str, ...] = ()
    neg_common: tuple[str, ...] = ()
    neg_uncommon: tuple[str, ...] = ()

    def ions(self, polarity: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
        if polarity == "positive":
            return self.pos_common, self.pos_uncommon
        return self.neg_common, self.neg_uncommon

    def species_name(self, n_c: int, n_db: int) -> str:
        prefix = f"{self.name} O-" if self.ether else f"{self.name} "
        return f"{prefix}{n_c}:{n_db}{self.name_suffix}"

    def formula_counts(self, n_c: int, n_db: int) -> dict[str, int]:
        return {"C": n_c + self.c0, "H": 2 * n_c - 2 * n_db + self.h0,
                "N": self.n, "O": self.o, "P": self.p, "S": self.s}


_HNaK = ("[M+H]+", "[M+Na]+", "[M+K]+")
_NaK = ("[M+Na]+", "[M+K]+")
_MH = ("[M-H]-",)
_Cl = ("[M+Cl]-", "[M+HCOO]-")
_GPL = "Glycerophospholipids"
_SPL = "Sphingolipids"
_GL = "Glycerolipids"

# Choline and ethanolamine lipids, sphingomyelins and ceramides ionize well in positive mode;
# anionic phospholipids (PS, PI, PG, PA) and sulfatides mainly in negative mode; neutral
# glycerolipids and cholesteryl esters only as Na+/K+ adducts in positive mode.
_CHOLINE = dict(pos_common=_HNaK, neg_uncommon=_Cl)
_ETHANOLAMINE = dict(pos_common=_HNaK, neg_common=_MH)
_ANIONIC = dict(pos_uncommon=_HNaK, neg_common=_MH)

LIPID_CLASSES: list[LipidClass] = [
    LipidClass("PC", _GPL, "Glycerophosphocholines", 8, 16, n=1, o=8, p=1, **_CHOLINE),
    LipidClass("PC", _GPL, "Glycerophosphocholines", 8, 18, n=1, o=7, p=1, n_range=(28, 44),
               max_db=10, ether=True, **_CHOLINE),
    LipidClass("LPC", _GPL, "Glycerophosphocholines", 8, 18, n=1, o=7, p=1, n_chains=1, n_range=(12, 24),
               max_db=6, **_CHOLINE),
    LipidClass("LPC", _GPL, "Glycerophosphocholines", 8, 20, n=1, o=6, p=1, n_chains=1, n_range=(14, 22),
               max_db=4, ether=True, **_CHOLINE),
    LipidClass("PE", _GPL, "Glycerophosphoethanolamines", 5, 10, n=1, o=8, p=1, **_ETHANOLAMINE),
    LipidClass("PE", _GPL, "Glycerophosphoethanolamines", 5, 12, n=1, o=7, p=1, n_range=(28, 44),
               max_db=10, ether=True, **_ETHANOLAMINE),
    LipidClass("LPE", _GPL, "Glycerophosphoethanolamines", 5, 12, n=1, o=7, p=1, n_chains=1, n_range=(12, 24),
               max_db=6, **_ETHANOLAMINE),
    LipidClass("PS", _GPL, "Glycerophosphoserines", 6, 10, n=1, o=10, p=1, **_ANIONIC),
    LipidClass("PS", _GPL, "Glycerophosphoserines", 6, 12, n=1, o=9, p=1, n_range=(28, 44),
               max_db=10, ether=True, **_ANIONIC),
    LipidClass("LPS", _GPL, "Glycerophosphoserines", 6, 12, n=1, o=9, p=1, n_chains=1, n_range=(12, 24),
               max_db=6, **_ANIONIC),
    LipidClass("LPS", _GPL, "Glycerophosphoserines", 6, 14, n=1, o=8, p=1, n_chains=1, n_range=(14, 22),
               max_db=4, ether=True, **_ANIONIC),
    LipidClass("PI", _GPL, "Glycerophosphoinositols", 9, 15, o=13, p=1, **_ANIONIC),
    LipidClass("PI", _GPL, "Glycerophosphoinositols", 9, 17, o=12, p=1, n_range=(28, 44),
               max_db=10, ether=True, **_ANIONIC),
    LipidClass("LPI", _GPL, "Glycerophosphoinositols", 9, 17, o=12, p=1, n_chains=1, n_range=(12, 24),
               max_db=6, **_ANIONIC),
    LipidClass("PG", _GPL, "Glycerophosphoglycerols", 6, 11, o=10, p=1, **_ANIONIC),
    LipidClass("PG", _GPL, "Glycerophosphoglycerols", 6, 13, o=9, p=1, n_range=(28, 44),
               max_db=10, ether=True, **_ANIONIC),
    LipidClass("LPG", _GPL, "Glycerophosphoglycerols", 6, 13, o=9, p=1, n_chains=1, n_range=(12, 24),
               max_db=6, **_ANIONIC),
    LipidClass("PA", _GPL, "Glycerophosphates", 3, 5, o=8, p=1, **_ANIONIC),
    LipidClass("PA", _GPL, "Glycerophosphates", 3, 7, o=7, p=1, n_range=(28, 44), max_db=10,
               ether=True, **_ANIONIC),
    LipidClass("LPA", _GPL, "Glycerophosphates", 3, 7, o=7, p=1, n_chains=1, n_range=(12, 24), max_db=6,
               **_ANIONIC),
    LipidClass("LPA", _GPL, "Glycerophosphates", 3, 9, o=6, p=1, n_chains=1, n_range=(14, 22), max_db=4,
               ether=True, **_ANIONIC),
    LipidClass("SM", _SPL, "Phosphosphingolipids", 5, 13, n=2, o=6, p=1, n_range=(28, 46),
               max_db=4, name_suffix=";O2", **_CHOLINE),
    LipidClass("SM", _SPL, "Phosphosphingolipids", 5, 13, n=2, o=7, p=1, n_range=(28, 46),
               max_db=4, name_suffix=";O3", **_CHOLINE),
    LipidClass("Cer", _SPL, "Ceramides", 0, 1, n=1, o=3, n_range=(28, 46), max_db=4,
               name_suffix=";O2", pos_common=_HNaK, neg_common=_MH, neg_uncommon=("[M+Cl]-",)),
    LipidClass("Cer", _SPL, "Ceramides", 0, 1, n=1, o=4, n_range=(28, 46), max_db=4,
               name_suffix=";O3", pos_common=_HNaK, neg_common=_MH, neg_uncommon=("[M+Cl]-",)),
    LipidClass("HexCer", _SPL, "Neutral glycosphingolipids", 6, 11, n=1, o=8, n_range=(28, 46),
               max_db=4, name_suffix=";O2", pos_common=_HNaK, neg_uncommon=("[M-H]-", "[M+Cl]-")),
    LipidClass("HexCer", _SPL, "Neutral glycosphingolipids", 6, 11, n=1, o=9, n_range=(28, 46),
               max_db=4, name_suffix=";O3", pos_common=_HNaK, neg_uncommon=("[M-H]-", "[M+Cl]-")),
    LipidClass("Hex2Cer", _SPL, "Neutral glycosphingolipids", 12, 21, n=1, o=13, n_range=(28, 46),
               max_db=4, name_suffix=";O2", pos_common=_HNaK, neg_uncommon=("[M-H]-", "[M+Cl]-")),
    LipidClass("Hex2Cer", _SPL, "Neutral glycosphingolipids", 12, 21, n=1, o=14, n_range=(28, 46),
               max_db=4, name_suffix=";O3", pos_common=_HNaK, neg_uncommon=("[M-H]-", "[M+Cl]-")),
    LipidClass("SHexCer", _SPL, "Acidic glycosphingolipids", 6, 11, n=1, o=11, s=1,
               n_range=(28, 46), max_db=4, name_suffix=";O2", pos_uncommon=_NaK, neg_common=_MH),
    LipidClass("SHexCer", _SPL, "Acidic glycosphingolipids", 6, 11, n=1, o=12, s=1,
               n_range=(28, 46), max_db=4, name_suffix=";O3", pos_uncommon=_NaK, neg_common=_MH),
    LipidClass("MG", _GL, "Monoradylglycerols", 3, 6, o=4, n_chains=1, n_range=(12, 24), max_db=6, pos_common=_NaK),
    LipidClass("DG", _GL, "Diradylglycerols", 3, 4, o=5, n_range=(26, 44), max_db=10, pos_common=_NaK),
    LipidClass("DG", _GL, "Diradylglycerols", 3, 6, o=4, n_range=(28, 44), max_db=10, ether=True,
               pos_common=_NaK),
    LipidClass("MGDG", _GL, "Glycosyldiradylglycerols", 9, 14, o=10, n_range=(26, 44), max_db=10,
               pos_common=_NaK, pos_uncommon=("[M+H]+",), neg_uncommon=_Cl),
    LipidClass("TG", _GL, "Triradylglycerols", 3, 2, o=6, n_chains=3, n_range=(40, 60), max_db=12, pos_common=_NaK),
    LipidClass("CE", "Sterol lipids", "Sterol esters", 27, 44, o=2, n_chains=1, n_range=(14, 24), max_db=6,
               pos_common=_NaK),
    LipidClass("CAR", "Fatty acyls", "Fatty acyl carnitines", 7, 13, n=1, o=4, n_chains=1, n_range=(2, 26),
               max_db=6, pos_common=_HNaK),
    LipidClass("FA", "Fatty acyls", "Fatty acids", 0, 0, o=2, n_chains=1, n_range=(12, 26), max_db=6,
               pos_uncommon=_NaK, neg_common=_MH),
]


def chain_max_double_bonds(length: int) -> int:
    """Most double bonds a common mammalian chain of this length carries (16:1, 18:3, 20:5, 22:6)."""
    if length < 10:
        return 0
    if length < 18:
        return 1
    if length < 20:
        return 3
    if length < 22:
        return 5
    return 6


def max_total_double_bonds(lc: LipidClass, n_c: int) -> int:
    """Most double bonds over all ways of splitting n_c carbons into the class's chains (14-24
    carbons each for multi-chain classes); one more for the sphingoid base (d18:2) and for the
    vinyl-ether bond that the O- notation counts in plasmalogens."""
    extra = 1 if (lc.ether or lc.name_suffix) else 0
    if lc.n_chains == 1:
        return chain_max_double_bonds(n_c) + extra
    lengths = range(14, 25)
    best = {0: 0}
    for _ in range(lc.n_chains):
        nxt = {}
        for total, db in best.items():
            for length in lengths:
                t = total + length
                if t <= n_c:
                    nxt[t] = max(nxt.get(t, -1), db + chain_max_double_bonds(length))
        best = nxt
    return best.get(n_c, -1) + extra if n_c in best else -1


def class_label(lc: LipidClass) -> str:
    return f"{lc.name} O-" if lc.ether else lc.name


def formula_string(counts: dict[str, int]) -> str:
    return "".join(f"{el}{counts[el] if counts[el] != 1 else ''}"
                   for el in ("C", "H", "N", "O", "P", "S") if counts[el])


def monoisotopic_mass(counts: dict[str, int]) -> float:
    return sum(ELEMENT_MASS[el] * k for el, k in counts.items())


def build_library(polarity: str, adducts: list[str] | None = None, chains: str = "even") -> pd.DataFrame:
    """One row per (species, ion) that the classes form in this polarity, restricted to the
    requested adducts."""
    if polarity not in DEFAULT_ADDUCTS:
        raise ValueError(f"polarity must be 'positive' or 'negative', not {polarity!r}")
    allowed = set(adducts or DEFAULT_ADDUCTS[polarity])
    unknown = allowed - set(ADDUCT_SHIFT)
    if unknown:
        raise ValueError(f"Unknown adducts {sorted(unknown)}; known: {sorted(ADDUCT_SHIFT)}")
    rows = []
    for lc in LIPID_CLASSES:
        common, uncommon = lc.ions(polarity)
        ions = [(a, True) for a in common if a in allowed] + [(a, False) for a in uncommon if a in allowed]
        if not ions:
            continue
        for n_c in range(lc.n_range[0], lc.n_range[1] + 1):
            if chains == "even" and n_c % 2:
                continue
            for n_db in range(0, min(lc.max_db, max_total_double_bonds(lc, n_c)) + 1):
                counts = lc.formula_counts(n_c, n_db)
                mass = monoisotopic_mass(counts)
                for adduct, is_common in ions:
                    rows.append({
                        "lipid": lc.species_name(n_c, n_db),
                        "class": class_label(lc),
                        "main_class": lc.main_class,
                        "category": lc.category,
                        "total_carbons": n_c,
                        "total_double_bonds": n_db,
                        "formula": formula_string(counts),
                        "neutral_mass": mass,
                        "ion": adduct,
                        "ion_mz": mass + ADDUCT_SHIFT[adduct],
                        "common_ion": is_common,
                    })
    return pd.DataFrame(rows).sort_values("ion_mz").reset_index(drop=True)


# ----------------------------------------------------------------------------
# Annotation
# ----------------------------------------------------------------------------

def match_candidates(mz_values, library: pd.DataFrame, ppm: float) -> pd.DataFrame:
    """Every library entry within `ppm` of each m/z, ranked common ion first, then by |ppm|."""
    lib_mz = library["ion_mz"].to_numpy()
    rows = []
    for mz in mz_values:
        tol = mz * ppm * 1e-6
        lo, hi = np.searchsorted(lib_mz, [mz - tol, mz + tol])
        if hi <= lo:
            continue
        hits = library.iloc[lo:hi].copy()
        hits.insert(0, "mz", mz)
        hits["ppm_error"] = (mz - hits["ion_mz"]) / hits["ion_mz"] * 1e6
        hits = hits[hits["ppm_error"].abs() <= ppm]
        # ties (same formula, e.g. LPC 18:0 = LPE 21:0) go to the even-carbon composition
        hits = hits.assign(_abs=hits["ppm_error"].abs().round(6), _odd=hits["total_carbons"] % 2).sort_values(
            ["common_ion", "_abs", "_odd"], ascending=[False, True, True]).drop(columns=["_abs", "_odd"])
        hits["rank"] = np.arange(1, len(hits) + 1)
        rows.append(hits)
    if not rows:
        return pd.DataFrame(columns=["mz", *library.columns, "ppm_error", "rank"])
    return pd.concat(rows, ignore_index=True)


def annotate(mz_values, intensity: pd.Series | None, library: pd.DataFrame, ppm: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (one row per m/z with the top candidate and flags, all candidates).

    `intensity` (indexed like mz_values, e.g. the mean over regions) is used for the
    possible_isotope flag; without it the flag is not computed."""
    mz_values = np.asarray(mz_values, dtype=float)
    cand = match_candidates(mz_values, library, ppm)
    # Re-rank with the support of other ions: a candidate whose species also matches other m/z
    # (e.g. PC 34:1 seen as [M+H]+ and [M+K]+) goes before one seen only here. This settles the
    # classic Na+/H+ ambiguity (PC 34:1 [M+Na]+ and PC 36:4 [M+H]+ are 3 ppm apart), which the
    # ppm error alone cannot, since such differences are within the instrument's error.
    if len(cand):
        mz_of_species = cand.groupby("lipid")["mz"].nunique()
        cand["n_other_ions"] = cand["lipid"].map(mz_of_species) - 1
        cand = cand.assign(_abs=cand["ppm_error"].abs().round(6), _odd=cand["total_carbons"] % 2).sort_values(
            ["mz", "common_ion", "n_other_ions", "_abs", "_odd"], ascending=[True, False, False, True, True]
        ).drop(columns=["_abs", "_odd"])
        cand["rank"] = cand.groupby("mz").cumcount() + 1
        cand = cand.reset_index(drop=True)
    out = pd.DataFrame({"mz": mz_values})
    top = cand[cand["rank"] == 1].set_index("mz")
    n_cand = cand.groupby("mz").size()
    n_cls = cand.groupby("mz")["class"].nunique()
    all_names = pd.Series(
        {mz: "; ".join(f"{l} {i} ({p:+.1f} ppm)" for l, i, p in zip(d["lipid"], d["ion"], d["ppm_error"]))
         for mz, d in cand.groupby("mz")},
        dtype=object,
    )
    # every class the m/z could belong to, each with its candidates and their ppm error
    all_classes = pd.Series(
        {mz: " | ".join(
            f"{c}: " + ", ".join(f"{l} {i} ({p:+.1f} ppm)" for l, i, p in zip(g["lipid"], g["ion"], g["ppm_error"]))
            for c, g in d.groupby("class", sort=False))
         for mz, d in cand.groupby("mz")},
        dtype=object,
    )
    for col in ["lipid", "class", "main_class", "category", "total_carbons", "total_double_bonds",
                "formula", "ion", "ion_mz", "ppm_error", "common_ion", "n_other_ions"]:
        out[col] = out["mz"].map(top[col]) if len(top) else np.nan
    out["n_candidates"] = out["mz"].map(n_cand).fillna(0).astype(int)
    out["n_classes"] = out["mz"].map(n_cls).fillna(0).astype(int)
    out["all_classes"] = out["mz"].map(all_classes).fillna("")
    out["all_candidates"] = out["mz"].map(all_names).fillna("")
    annotated = out["n_candidates"] > 0

    # possible 13C isotope: a more intense peak 1.00336 Da lower (within the same tolerance)
    iso = np.zeros(len(out), dtype=bool)
    iso_of = [""] * len(out)
    if intensity is not None:
        inten = np.asarray(intensity, dtype=float)
        for i, mz in enumerate(mz_values):
            target = mz - C13_SPACING
            j = np.argmin(np.abs(mz_values - target))
            if abs(mz_values[j] - target) <= target * ppm * 1e-6 * 2 and inten[j] > inten[i]:
                iso[i] = True
                iso_of[i] = f"{mz_values[j]:.4f}"
    out["possible_isotope_of"] = iso_of

    species_counts = out.loc[annotated, "lipid"].value_counts()
    flags = []
    for i, row in out.iterrows():
        f = []
        if row["n_candidates"] > 1:
            f.append("several_candidates")
        if row["n_classes"] > 1:
            f.append("several_classes")
        if row["n_candidates"] and not bool(row["common_ion"]):
            f.append("uncommon_ion")
        if iso[i]:
            f.append("possible_isotope")
        if row["n_candidates"] and species_counts.get(row["lipid"], 0) > 1:
            f.append("several_ions")
        flags.append(", ".join(f))
    out["flags"] = flags
    out["used_in_profiles"] = annotated & ~iso
    return out, cand


# ----------------------------------------------------------------------------
# Profiles
# ----------------------------------------------------------------------------

DB_BINS = [("0 DB", 0, 0), ("1 DB", 1, 1), ("2-3 DB", 2, 3), (">=4 DB", 4, 99)]


def species_intensity(annot: pd.DataFrame, intensities: pd.DataFrame) -> pd.DataFrame:
    """Species x sample/region summed intensity (all ions of a species summed), with the
    species' class, carbons and double bonds. `intensities` is m/z (rows, aligned with annot)
    x columns."""
    used = annot["used_in_profiles"].to_numpy()
    sub = intensities.loc[used].copy()
    keys = annot.loc[used, ["lipid", "class", "total_carbons", "total_double_bonds"]]
    sub.index = pd.MultiIndex.from_frame(keys)
    return sub.groupby(level=[0, 1, 2, 3]).sum()


def class_profile(species: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Per column (region or sample): class abundance, class share (%), intensity-weighted
    mean carbons and double bonds per class, share of each double-bond bin per class."""
    classes = species.index.get_level_values("class")
    carbons = species.index.get_level_values("total_carbons").to_numpy(dtype=float)
    dbs = species.index.get_level_values("total_double_bonds").to_numpy(dtype=float)
    abundance = species.groupby(level="class").sum()
    share = abundance / abundance.sum(axis=0) * 100
    mean_c, mean_db, bins = {}, {}, []
    for cls in abundance.index:
        mask = (classes == cls)
        w = species.to_numpy()[mask]
        tot = w.sum(axis=0)
        tot_safe = np.where(tot > 0, tot, np.nan)
        mean_c[cls] = (carbons[mask][:, None] * w).sum(axis=0) / tot_safe
        mean_db[cls] = (dbs[mask][:, None] * w).sum(axis=0) / tot_safe
        for label, lo, hi in DB_BINS:
            in_bin = (dbs[mask] >= lo) & (dbs[mask] <= hi)
            bins.append(pd.Series(w[in_bin].sum(axis=0) / tot_safe * 100, index=species.columns,
                                  name=(cls, label)))
    cols = species.columns
    n_species = pd.Series(classes).value_counts()
    return {
        "abundance": abundance,
        "share": share,
        "mean_carbons": pd.DataFrame(mean_c, index=cols).T,
        "mean_double_bonds": pd.DataFrame(mean_db, index=cols).T,
        "double_bond_bins": pd.DataFrame(bins).rename_axis(["class", "bin"]),
        "n_species": n_species.rename("n_species"),
    }


def group_tests(values: pd.DataFrame, labels: pd.Series, family: str, alpha: float) -> pd.DataFrame:
    """Rows = classes, columns = samples. One-way ANOVA (t-test with 2 groups) per class
    between groups, BH FDR within the family, eta²."""
    groups = list(dict.fromkeys(labels))
    rows = []
    for cls, row in values.iterrows():
        v = [row[labels.index[labels == g]].to_numpy(dtype=float) for g in groups]
        v = [x[np.isfinite(x)] for x in v]
        if any(len(x) < 2 for x in v):
            continue
        allv = np.concatenate(v)
        if np.allclose(allv, allv[0]):
            stat, p, eta2 = 0.0, 1.0, 0.0
        else:
            stat, p = stats.ttest_ind(*v) if len(groups) == 2 else stats.f_oneway(*v)
            ss_t = ((allv - allv.mean()) ** 2).sum()
            eta2 = sum(len(x) * (x.mean() - allv.mean()) ** 2 for x in v) / ss_t
        r = {"family": family, "class": cls, "statistic": stat, "p_value": p, "eta2": eta2}
        for g, x in zip(groups, v):
            r[f"mean_{g}"] = x.mean()
        rows.append(r)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["q_value"] = multipletests(df["p_value"].fillna(1.0), method="fdr_bh")[1]
    df["significant"] = df["q_value"] < alpha
    return df.sort_values(["q_value", "eta2"], ascending=[True, False]).reset_index(drop=True)


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def _save(fig, outdir: Path, name: str):
    fig.savefig(outdir / "figures" / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def class_colors(classes) -> dict[str, str]:
    classes = list(classes)
    palette = region_palette(len(classes))
    return dict(zip(classes, palette))


def plot_annotation_summary(annot: pd.DataFrame, outdir: Path, ppm: float, polarity: str):
    hit = annot[annot["n_candidates"] > 0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    if hit.empty:
        for ax in axes:
            ax.axis("off")
        axes[0].text(0, 0.5, f"No m/z annotated within {ppm} ppm ({polarity} mode).", fontsize=11)
        _save(fig, outdir, "lipid_annotation_summary.svg")
        return
    counts = hit.groupby(["class", "ion"]).size().unstack(fill_value=0)
    counts = counts.loc[counts.sum(axis=1).sort_values().index]
    counts.plot.barh(stacked=True, ax=axes[0], color=region_palette(counts.shape[1]), width=0.8)
    axes[0].set_xlabel("m/z annotated (top candidate)")
    axes[0].set_ylabel("")
    axes[0].legend(title="Ion", frameon=False, fontsize=8)
    axes[0].set_title(f"{len(hit)} of {len(annot)} m/z annotated ({polarity}, {ppm:g} ppm)", fontsize=10)
    axes[1].hist(hit["ppm_error"], bins=np.linspace(-ppm, ppm, 21), color="#4a6fa5", edgecolor="white")
    axes[1].axvline(0, color="#555555", lw=0.8, ls="--")
    axes[1].set_xlabel("Mass error of the top candidate (ppm)")
    axes[1].set_ylabel("m/z")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Putative lipid annotation (MS1, sum composition)", fontsize=11)
    _save(fig, outdir, "lipid_annotation_summary.svg")


def plot_class_share(share: pd.DataFrame, outdir: Path, name: str, title: str, colors: dict):
    order = share.mean(axis=1).sort_values(ascending=False).index
    data = share.loc[order].T
    fig, ax = plt.subplots(figsize=(max(5, 0.6 * len(data) + 3), 5))
    data.plot.bar(stacked=True, ax=ax, color=[colors[c] for c in data.columns], width=0.8)
    ax.set_ylabel("Share of the annotated lipid signal (%)")
    ax.set_xlabel("")
    ax.set_ylim(0, 100)
    ax.legend(title="Class", bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False, fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    _save(fig, outdir, name)


def plot_db_bins(bins: pd.DataFrame, share: pd.DataFrame, outdir: Path, name: str, title: str, n_classes: int = 8):
    top = share.mean(axis=1).sort_values(ascending=False).index[:n_classes]
    top = [c for c in top if c in bins.index.get_level_values("class")]
    if not top:
        return
    ncol = min(4, len(top))
    nrow = int(np.ceil(len(top) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.0 * nrow), squeeze=False, sharey=True)
    bin_colors = ["#4d4d4d", "#6baed6", "#f4a742", "#c0392b"]
    for ax, cls in zip(axes.flat, top):
        d = bins.loc[cls].T[[b[0] for b in DB_BINS]]
        d.plot.bar(stacked=True, ax=ax, color=bin_colors, width=0.8, legend=False)
        ax.set_title(cls, fontsize=9)
        ax.set_ylim(0, 100)
        ax.set_xlabel("")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.flat[len(top):]:
        ax.axis("off")
    axes[0, 0].set_ylabel("% of class signal")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in bin_colors]
    fig.legend(handles, [b[0] for b in DB_BINS], title="Total double bonds", loc="upper center",
               ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04), fontsize=8)
    fig.suptitle(title, fontsize=10, y=1.09)
    fig.tight_layout()
    _save(fig, outdir, name)


def plot_group_classes(values: pd.DataFrame, labels: pd.Series, tests: pd.DataFrame, outdir: Path,
                       name: str, ylabel: str, title: str, n: int = 12):
    order = tests["class"].tolist()[:n] if not tests.empty else values.index.tolist()[:n]
    if not order:
        return
    groups = list(dict.fromkeys(labels))
    colors = dict(zip(groups, region_palette(len(groups))))
    long = values.loc[order].T.assign(Group=labels).melt(id_vars="Group", var_name="class", value_name="value")
    fig, ax = plt.subplots(figsize=(max(6, 0.8 * len(order) + 2), 4.5))
    sns.boxplot(data=long, x="class", y="value", hue="Group", palette=colors, ax=ax, fliersize=0,
                boxprops={"alpha": 0.5}, order=order, hue_order=groups)
    sns.stripplot(data=long, x="class", y="value", hue="Group", palette=colors, ax=ax, dodge=True,
                  size=4, order=order, hue_order=groups, legend=False)
    q = tests.set_index("class")["q_value"] if not tests.empty else pd.Series(dtype=float)
    labels_x = [f"{c}\nq={q[c]:.2g}" if c in q.index else c for c in order]
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels_x, fontsize=8)
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.legend(title="Group", frameon=False, fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, outdir, name)


# ----------------------------------------------------------------------------
# Helpers for the command
# ----------------------------------------------------------------------------

def add_lipid_columns(table: pd.DataFrame, annot: pd.DataFrame, tol_da: float = 0.0015) -> pd.DataFrame:
    """Adds the top-candidate lipid columns to a table with an 'mz' column (matched to the
    nearest annotated m/z within tol_da; the m/z in other tables are rounded to 3 decimals)."""
    cols = ["lipid", "class", "ion", "ppm_error", "n_candidates", "flags"]
    ref = annot.sort_values("mz")
    ref_mz = ref["mz"].to_numpy()
    out = table.copy()
    mz = pd.to_numeric(out["mz"], errors="coerce").to_numpy()
    idx = np.clip(np.searchsorted(ref_mz, mz), 1, len(ref_mz) - 1) if len(ref_mz) > 1 else np.zeros(len(mz), int)
    if len(ref_mz) > 1:
        left_closer = np.abs(mz - ref_mz[idx - 1]) <= np.abs(mz - ref_mz[idx])
        idx = np.where(left_closer, idx - 1, idx)
    ok = np.isfinite(mz) & (np.abs(mz - ref_mz[idx]) <= tol_da) if len(ref_mz) else np.zeros(len(mz), bool)
    for c in cols:
        vals = ref[c].to_numpy()[idx] if len(ref_mz) else np.full(len(mz), np.nan)
        out[f"lipid_{c}" if c != "lipid" else "lipid"] = np.where(ok, vals, None)
    return out


def annotation_warnings(mz: np.ndarray, n_hit: int, ppm: float, width_da: pd.Series | None) -> list[str]:
    """Hints when few m/z are annotated: tolerance narrower than the peaks, or a mass defect
    (decimal part of the m/z) unlike that of lipids."""
    if len(mz) == 0 or n_hit >= 0.1 * len(mz):
        return []
    out = [f"only {n_hit} of {len(mz)} m/z ({n_hit / len(mz):.0%}) match a lipid within {ppm:g} ppm."]
    if width_da is not None and width_da.notna().any():
        width_ppm = float(np.nanmedian(width_da.to_numpy(dtype=float) / mz * 1e6))
        if width_ppm > 3 * ppm:
            out.append(f"the peak intervals of the average file are about +/-{width_ppm:.0f} ppm wide, much "
                       f"wider than the {ppm:g} ppm tolerance: check the instrument's mass accuracy and "
                       "calibration before widening --ppm (a wide tolerance gives many false candidates).")
    lipid_range = (mz > 500) & (mz < 1000)
    if lipid_range.sum() >= 10:
        defect = np.median(mz[lipid_range] - np.floor(mz[lipid_range]))
        if not 0.25 <= defect <= 0.75:
            out.append(f"between m/z 500 and 1000 the median mass defect (decimal part of the m/z) is "
                       f"{defect:.2f}, while lipids there have about 0.3-0.7: these peaks are probably not "
                       "lipids, or the m/z axis is shifted (calibration).")
    return out


def per_tissue_intensities(intens: pd.DataFrame, cfg: dict):
    """m/z x tissue intensities (raw average-file values, no imputation) and the group of
    each tissue, as in `sample-level`. Returns (None, None, reason) when the groups don't allow
    a comparison (fewer than 2 groups, or a group with fewer than 2 tissues)."""
    from .sample_level import default_group, match_average_columns  # avoids a circular import
    try:
        mapping = match_average_columns(cfg["region_files"], list(intens.columns))
    except SystemExit as e:
        return None, None, str(e)
    regions = list(cfg["region_files"])
    sample_int = intens[[mapping[r] for r in regions]].copy()
    sample_int.columns = regions
    group_of = cfg.get("groups") or {}
    labels = pd.Series([group_of.get(r, default_group(r)) for r in regions], index=regions, name="Group")
    counts = labels.value_counts()
    if len(counts) < 2 or (counts < 2).any():
        return None, None, ("needs at least 2 groups with at least 2 tissues each (groups found: "
                            + ", ".join(f"{g} n={n}" for g, n in counts.items()) + ")")
    return sample_int, labels, ""


def resolve_polarity_ppm(args_polarity, args_ppm, cfg: dict) -> tuple[str, float, list[str]]:
    notes = []
    polarity = args_polarity or cfg.get("polarity")
    if polarity is None:
        polarity = "positive"
        notes.append("No polarity given (--polarity or \"polarity\" in the config): positive mode assumed.")
    polarity = str(polarity).lower()
    if polarity not in DEFAULT_ADDUCTS:
        raise SystemExit(f"polarity must be 'positive' or 'negative', not {polarity!r}")
    ppm = float(args_ppm if args_ppm is not None else (cfg.get("ppm") or DEFAULT_PPM))
    return polarity, ppm, notes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--basedir", type=str, default=".")
    parser.add_argument("--outdir", type=str, default="lipids_output")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--polarity", choices=["positive", "negative"], default=None,
                        help="Ion mode of the acquisition (default: config 'polarity', else positive)")
    parser.add_argument("--ppm", type=float, default=None,
                        help=f"Mass tolerance in ppm (default: config 'ppm', else {DEFAULT_PPM:g})")
    parser.add_argument("--adducts", nargs="+", default=None,
                        help="Adducts to consider (default: " + "; ".join(
                            f"{k}: {' '.join(v)}" for k, v in DEFAULT_ADDUCTS.items()) + ")")
    parser.add_argument("--chains", choices=["even", "all"], default="even",
                        help="Total chain carbon numbers to generate: even only (default) or all")
    parser.add_argument("--alpha", type=float, default=0.05, help="FDR threshold for the group comparisons")
    parser.add_argument("--annotate-table", action="append", default=[],
                        help="Table with an 'mz' column to which the lipid columns are added (repeatable)")
    args = parser.parse_args()

    base_dir = Path(args.basedir).resolve()
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = base_dir / outdir
    (outdir / "tables").mkdir(parents=True, exist_ok=True)
    (outdir / "figures").mkdir(parents=True, exist_ok=True)

    cfg = load_run_config(args.config, base_dir)
    polarity, ppm, notes = resolve_polarity_ppm(args.polarity, args.ppm, cfg)
    for n in notes:
        print("   NOTE: " + n)

    print(f"1) Lipid library ({polarity} mode, {args.chains} chains)...")
    library = build_library(polarity, args.adducts, args.chains)
    print(f"   {library['lipid'].nunique()} species, {len(library)} ions, "
          f"{library['class'].nunique()} classes")

    print(f"2) Annotating the m/z of the average file within {ppm:g} ppm...")
    avg_df = load_average_file(base_dir / cfg["average_file"])
    region_cols = [c for c in avg_df.columns if c.startswith("avg_")]
    intens = avg_df[region_cols].apply(pd.to_numeric, errors="coerce").clip(lower=0).fillna(0.0)
    annot, cand = annotate(avg_df["mz"].to_numpy(), intens.mean(axis=1).to_numpy(), library, ppm)
    annot.to_csv(outdir / "tables" / "lipid_annotation.csv", index=False)
    cand.to_csv(outdir / "tables" / "lipid_annotation_all_candidates.csv", index=False)
    hit = annot["n_candidates"] > 0
    n_iso = int((hit & annot["flags"].str.contains("possible_isotope")).sum())
    print(f"   {int(hit.sum())} of {len(annot)} m/z have at least one candidate; "
          f"{int(annot['used_in_profiles'].sum())} used in the profiles "
          f"({n_iso} left out as possible 13C isotopes)")
    for line in annotation_warnings(annot["mz"].to_numpy(), int(hit.sum()), ppm, avg_df.get("width_da")):
        print("   WARNING: " + line)
    plot_annotation_summary(annot, outdir, ppm, polarity)

    for path_arg in args.annotate_table:
        path = Path(path_arg)
        if not path.is_absolute():
            path = base_dir / path
        if not path.exists():
            print(f"   (table not found, skipped: {path})")
            continue
        table = pd.read_csv(path)
        if "mz" not in table.columns:
            print(f"   (no 'mz' column, skipped: {path})")
            continue
        out_path = outdir / "tables" / f"{path.stem}_lipids.csv"
        add_lipid_columns(table, annot).to_csv(out_path, index=False)
        print(f"   lipid columns added: {out_path.name}")

    if not annot["used_in_profiles"].any():
        print("   No annotated m/z: no lipid profiles.")
        print(f"\nDone. Results in: {outdir}")
        return

    print("3) Lipid class profile per region (descriptive)...")
    intens.columns = [c.removeprefix("avg_") for c in region_cols]
    species = species_intensity(annot, intens)
    prof = class_profile(species)
    colors = class_colors(prof["share"].mean(axis=1).sort_values(ascending=False).index)
    prof["share"].round(3).to_csv(outdir / "tables" / "lipid_class_share_per_region.csv")
    prof["abundance"].to_csv(outdir / "tables" / "lipid_class_abundance_per_region.csv")
    prof["mean_carbons"].round(3).to_csv(outdir / "tables" / "lipid_mean_carbons_per_region.csv")
    prof["mean_double_bonds"].round(3).to_csv(outdir / "tables" / "lipid_mean_double_bonds_per_region.csv")
    prof["double_bond_bins"].round(2).to_csv(outdir / "tables" / "lipid_double_bond_bins_per_region.csv")
    species.to_csv(outdir / "tables" / "lipid_species_intensity_per_region.csv")
    plot_class_share(prof["share"], outdir, "lipid_class_share_per_region.svg",
                     "Lipid class share per region (descriptive)", colors)
    plot_db_bins(prof["double_bond_bins"], prof["share"], outdir, "lipid_unsaturation_per_region.svg",
                 "Unsaturation of the main classes per region (descriptive)")

    print("4) Lipid class profile per experimental group (one observation per tissue)...")
    sample_int, labels, reason = per_tissue_intensities(intens, cfg)
    if sample_int is None:
        print(f"   skipped: {reason}")
    else:
        sp = species_intensity(annot, sample_int)
        sprof = class_profile(sp)
        groups = list(dict.fromkeys(labels))
        print("   groups: " + ", ".join(f"{g} (n={int((labels == g).sum())})" for g in groups))
        log_abund = np.log2(sprof["abundance"] + 1)
        tests = pd.concat([
            group_tests(log_abund, labels, "log2 class abundance", args.alpha),
            group_tests(sprof["share"], labels, "class share (%)", args.alpha),
            group_tests(sprof["mean_double_bonds"], labels, "mean double bonds", args.alpha),
            group_tests(sprof["mean_carbons"], labels, "mean total carbons", args.alpha),
        ], ignore_index=True)
        tests.to_csv(outdir / "tables" / "lipid_class_group_tests.csv", index=False)
        sprof["share"].round(3).to_csv(outdir / "tables" / "lipid_class_share_per_sample.csv")
        sprof["mean_double_bonds"].round(3).to_csv(outdir / "tables" / "lipid_mean_double_bonds_per_sample.csv")
        group_share = sprof["share"].T.groupby(labels).mean().T
        plot_class_share(group_share, outdir, "lipid_class_share_per_group.svg",
                         "Lipid class share, mean per group", class_colors(group_share.index) | colors)
        for fam, values, fname, ylabel in [
            ("class share (%)", sprof["share"], "lipid_class_share_by_group.svg", "Share of annotated lipid signal (%)"),
            ("mean double bonds", sprof["mean_double_bonds"], "lipid_mean_double_bonds_by_group.svg",
             "Mean total double bonds"),
        ]:
            t = tests[tests["family"] == fam] if not tests.empty else tests
            plot_group_classes(values, labels, t, outdir, fname, ylabel,
                               f"{fam} per tissue, by group (ANOVA/t-test, BH-FDR q under each class)")
        n_sig = int(tests["significant"].sum()) if not tests.empty else 0
        print(f"   {len(tests)} tests, {n_sig} with q < {args.alpha}")

    print(f"\nDone. Results in: {outdir}")
    print("Annotations are putative (exact mass only, sum composition): check the flags and, for key")
    print("lipids, confirm with MS/MS or a standard.")


if __name__ == "__main__":
    main()
