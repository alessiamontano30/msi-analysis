"""
Comparative PCA between regions (clusters) from MS imaging (MALDI) data, SCiLS Lab style.

Each region file exported from SCiLS (e.g. "IR_6-Total Ion Count.csv") contains, for a single
region, the intensity of many "fine" m/z columns for each pixel (row = pixel/spot). The fine
columns are grouped (variable number per peak) around the nominal m/z values listed in the
SCiLS average file, using each peak's integration interval. This command:

  1. Reads the N region files (N and the file names come from the configuration, see --config
     below), groups the fine columns into the nominal m/z values (using the average file as a
     reference/check) and builds a pixel x m/z matrix with the region label for each pixel
     (each pixel = one "replicate" of the region).
  2. Applies the required normalization: log2 transform (with pseudocount) followed by
     auto-scaling (centering on the mean and scaling by the standard deviation of each
     variable/m-z, computed over the whole pixel pool).
  3. Runs a PCA on the pixels and produces:
       - a score plot (PC1 vs PC2, and optionally other PC pairs) colored by region, with 95%
         confidence ellipses per region;
       - statistics on the PCA scores: one-way ANOVA + post-hoc Tukey HSD for each PC, and
         MANOVA on the first PCs, with effect sizes. With pixels as observations the p-values
         are almost always tiny and are not inferential (pixels of one section are not
         independent replicates): read the effect sizes. For inference between conditions use
         `sample-level`;
       - a loading plot (PC1 vs PC2) highlighting the analytes (m/z) with the greatest impact
         on region separation, cross-referenced with the average file's per-region mean
         intensities to indicate in which region the analyte is most abundant.
  4. Saves all the tables (CSV) and figures (PNG) into an output folder.

Usage:
    msi-stats analyze                          # files in the current folder (auto-detected)
    msi-stats analyze --outdir pca_output --top-n 15 --max-points-per-region 4000
    msi-stats analyze --config msi_config.json  # on a different MSI sample (see
                                                # msi_config.example.json for the schema)

Requires: pandas, numpy, scikit-learn, scipy, statsmodels, matplotlib.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

from sklearn.decomposition import PCA
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.multivariate.manova import MANOVA


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------

# Fallback m/z grouping, used only if the average file has no "Interval Width (+/- Da)" column
MZ_GAP_DA = 0.05          # threshold (Da) to group fine columns into the same nominal m/z
MZ_MATCH_TOL_DA = 0.01    # tolerance to match a group to the average file's nominal m/z
PSEUDOCOUNT = 1.0         # additive constant before log2, to handle intensity = 0


REGION_SUFFIX = "-Total Ion Count"


def _header_lines(path: Path, n: int = 40) -> list[str]:
    lines = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for _ in range(n):
            line = f.readline()
            if not line:
                break
            lines.append(line)
            if line.startswith("m/z"):
                break
    return lines


def read_labelled_table(path: str | Path, label_cols: list[str], **kwargs) -> pd.DataFrame:
    """Reads a CSV written by an earlier step, keeping the region/group label columns as text:
    a region named "101" must not come back as the number 101, nor one named "NA" as a missing
    value, or it no longer matches the region names of the configuration."""
    return pd.read_csv(path, dtype={c: str for c in label_cols}, keep_default_na=False,
                       na_values=[""], **kwargs)


def detect_config(data_dir: Path) -> dict:
    """Recognizes the average file (header with 'Average intensity') and the region files
    (every other SCiLS CSV with an 'm/z' header row)."""
    average, regions = [], {}
    for path in sorted(data_dir.glob("*.csv")):
        lines = _header_lines(path)
        if not lines or not lines[-1].startswith("m/z"):
            continue
        if "Average intensity" in lines[-1]:
            average.append(path.name)
            continue
        label = path.stem
        if label.endswith(REGION_SUFFIX):
            label = label[: -len(REGION_SUFFIX)]
        regions[label.strip()] = path.name

    if len(average) != 1:
        found = ", ".join(average) if average else "none"
        raise SystemExit(
            f"The folder must contain exactly one average file (SCiLS export with 'Average "
            f"intensity' columns). Found: {found}.\n"
            "If there are several, put an msi_config.json in the folder saying which one to use."
        )
    if len(regions) < 2:
        raise SystemExit(f"At least 2 region files are needed, found {len(regions)} in {data_dir}.")
    return {"region_files": regions, "average_file": average[0],
            "mz_gap_da": MZ_GAP_DA, "mz_match_tol_da": MZ_MATCH_TOL_DA, "pseudocount": PSEUDOCOUNT}


def load_run_config(config_path: str | Path | None, base_dir: Path) -> dict:
    """Loads the run configuration: region -> file mapping, average file, m/z thresholds.

    Without --config (config_path=None), uses `msi_config.json` in the data folder if there is
    one, otherwise recognizes the SCiLS exports in the data folder automatically
    (`detect_config`). 'mz_gap_da', 'mz_match_tol_da' and 'pseudocount' are optional in the
    JSON: if absent, the module defaults are used. 'mz_gap_da' and 'mz_match_tol_da' only
    matter if the average file has no "Interval Width (+/- Da)" column.
    """
    if config_path is None:
        candidate = Path(base_dir) / "msi_config.json"
        if not candidate.exists():
            print(f"No --config given: recognizing the SCiLS exports in {Path(base_dir).resolve()}")
            return {**detect_config(Path(base_dir)), "groups": None}
        config_path = candidate
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = base_dir / config_path
    # utf-8-sig: also accepts files saved with a BOM (e.g. by Windows Notepad)
    with open(config_path, encoding="utf-8-sig") as f:
        cfg = json.load(f)
    return {
        "region_files": cfg["region_files"],
        "average_file": cfg["average_file"],
        "mz_gap_da": cfg.get("mz_gap_da", MZ_GAP_DA),
        "mz_match_tol_da": cfg.get("mz_match_tol_da", MZ_MATCH_TOL_DA),
        "pseudocount": cfg.get("pseudocount", PSEUDOCOUNT),
        # Optional region -> experimental group mapping, only used by `sample-level`.
        "groups": cfg.get("groups"),
        # Optional, only used by `lipids`: ion mode and mass tolerance of the annotation.
        "polarity": cfg.get("polarity"),
        "ppm": cfg.get("ppm"),
        # Optional, only used by `spatial`: section -> imzML file (found automatically otherwise).
        "imzml_files": cfg.get("imzml_files"),
    }


def resolve_input_table(path_arg: str | None, default_name: str, base_dir: Path, outdir: Path) -> Path:
    """Path of a table produced by an earlier command (e.g. pca_loadings_top.csv).

    Not given -> <outdir>/tables/<default_name>, i.e. where the earlier command wrote it with
    the same --basedir/--outdir. Given as a relative path -> resolved against --basedir, like
    the config and region files. Never resolved against the current working directory, so the
    result doesn't depend on where the command is launched from.
    """
    if path_arg is None:
        return outdir / "tables" / default_name
    path = Path(path_arg)
    return path if path.is_absolute() else base_dir / path


# ----------------------------------------------------------------------------
# Parsing SCiLS files ("#" comment lines, then an "m/z;..." header row)
# ----------------------------------------------------------------------------

def _find_header_row(path: Path) -> int:
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if line.startswith("m/z"):
                return i
    raise ValueError(f"'m/z' header row not found in {path}")


def load_average_file(path: Path) -> pd.DataFrame:
    """Reads the *_average.csv file: one row per nominal m/z, with average intensity per
    region, SCiLS color and name (if annotated), and the peak's integration half-width
    ('width_da', from "Interval Width (+/- Da)") when the export includes it."""
    header_idx = _find_header_row(path)
    df = pd.read_csv(path, sep=";", skiprows=header_idx, decimal=".")
    df = df.rename(columns={"m/z": "mz", "Interval Width (+/- Da)": "width_da"})
    avg_cols = [c for c in df.columns if c.startswith("Average intensity")]
    rename = {}
    for c in avg_cols:
        # "Average intensity (Peak Area) - IR_6 - Total Ion Count" -> "IR_6"; the "reg seg" /
        # "tes tot" words that SCiLS adds to segmentation-derived region names are dropped
        token = c.split(" - ")[1].replace("reg seg", "").replace("tes tot", "").strip()
        rename[c] = f"avg_{token}"
    df = df.rename(columns=rename)
    keep = ["mz"] + (["width_da"] if "width_da" in df.columns else []) + ["Color", "Name"] + list(rename.values())
    return df[keep].sort_values("mz").reset_index(drop=True)


def _group_fine_mz(fine_mz: np.ndarray, gap_da: float = MZ_GAP_DA) -> list[np.ndarray]:
    """Groups a sorted array of fine m/z values into consecutive blocks separated by small
    gaps (< gap_da): each block corresponds to a single nominal m/z."""
    groups = []
    current = [0]
    for i in range(1, len(fine_mz)):
        if fine_mz[i] - fine_mz[i - 1] < gap_da:
            current.append(i)
        else:
            groups.append(np.array(current))
            current = [i]
    groups.append(np.array(current))
    return groups


def _group_fine_mz_by_interval(
    fine_mz: np.ndarray, nominal_mz: np.ndarray, width_da: np.ndarray
) -> list[np.ndarray]:
    """Assigns each fine m/z column to the peak whose SCiLS integration interval
    (nominal m/z +/- Interval Width) contains it; returns one block of column indices per
    nominal m/z, in the same order. Each interval is widened by half the sampling step of
    the fine columns, because a peak's first/last sample can sit just outside its window
    (by < 0.001 Da in the exports we tested). Raises ValueError if a column falls in no interval
    or in more than one, or if a peak gets no column."""
    margin = np.median(np.diff(fine_mz)) / 2
    inside = np.abs(fine_mz[:, None] - nominal_mz[None, :]) <= width_da[None, :] + margin
    hits = inside.sum(axis=1)

    lines = []
    if (hits == 0).any():
        lines.append(
            f"- {(hits == 0).sum()} fine m/z fall outside every peak interval: "
            + ", ".join(f"{mz:.4f}" for mz in fine_mz[hits == 0])
        )
    if (hits > 1).any():
        lines.append(
            f"- {(hits > 1).sum()} fine m/z fall in more than one peak interval (overlapping peaks): "
            + ", ".join(
                f"{fine_mz[k]:.4f} ({' / '.join(f'{mz:.3f}' for mz in nominal_mz[inside[k]])})"
                for k in np.where(hits > 1)[0]
            )
        )
    empty = ~inside.any(axis=0)
    if empty.any():
        lines.append(
            f"- {empty.sum()} m/z of the average file have no fine column in their interval: "
            + ", ".join(f"{mz:.3f}" for mz in nominal_mz[empty])
        )
    if lines:
        raise ValueError(
            f"fine m/z columns don't match the average file's peak intervals "
            f"(Interval Width + {margin:.4f} Da margin):\n" + "\n".join(lines)
        )
    return [np.where(inside[:, j])[0] for j in range(len(nominal_mz))]


def diagnose_mz_grouping(
    fine_mz: np.ndarray, nominal_mz: np.ndarray, gap_da: float, match_tol_da: float
) -> str:
    """Explains why the fine m/z columns of a region file don't group cleanly into the
    average file's nominal m/z: which nominal m/z are missing, split into several groups
    (gap too small) or merged with a neighbour (gap too large), which groups are too far from
    their nominal value (match tolerance too strict), and which mz_gap_da / mz_match_tol_da
    values would work for this file. Each fine column is attributed to its nearest nominal m/z."""
    nearest = np.abs(fine_mz[:, None] - nominal_mz[None, :]).argmin(axis=1)
    lines = []

    missing = [nominal_mz[i] for i in range(len(nominal_mz)) if i not in set(nearest)]
    if missing:
        lines.append(
            f"- {len(missing)} m/z of the average file have no fine column in this file: "
            + ", ".join(f"{mz:.3f}" for mz in missing)
        )

    groups = _group_fine_mz(fine_mz, gap_da)
    groups_per_nominal = {}
    merged = []
    for idx in groups:
        covered = sorted(set(nearest[idx]))
        if len(covered) > 1:
            merged.append(" + ".join(f"{nominal_mz[i]:.3f}" for i in covered))
        for i in covered:
            groups_per_nominal[i] = groups_per_nominal.get(i, 0) + 1
    diffs = np.diff(fine_mz)
    same = nearest[1:] == nearest[:-1]
    widest_gap = pd.Series(diffs[same]).groupby(nearest[1:][same]).max()
    split = [
        f"{nominal_mz[i]:.3f} ({n} groups, widest gap {widest_gap.get(i, 0.0):.4f} Da)"
        for i, n in sorted(groups_per_nominal.items()) if n > 1
    ]
    if split:
        lines.append(f"- {len(split)} m/z split into several groups (mz_gap_da too small): " + ", ".join(split))
    if merged:
        lines.append(f"- {len(merged)} groups merge different m/z (mz_gap_da too large): " + ", ".join(merged))

    offsets = pd.Series(fine_mz).groupby(nearest).mean() - nominal_mz[sorted(set(nearest))]
    too_far = offsets[offsets.abs() > match_tol_da]
    if len(too_far):
        lines.append(
            f"- {len(too_far)} m/z are more than mz_match_tol_da={match_tol_da} from the average file: "
            + ", ".join(f"{nominal_mz[i]:.3f} (off by {d:+.4f})" for i, d in too_far.items())
        )

    max_within = diffs[same].max() if same.any() else 0.0
    min_between = diffs[~same].min() if (~same).any() else np.inf
    if max_within < min_between:
        lines.append(
            f"Suggested: any mz_gap_da greater than {max_within:.4f} and up to {min_between:.4f} "
            f"(e.g. {(max_within + min_between) / 2:.3f}) groups this file correctly"
            + (f", with mz_match_tol_da of at least {offsets.abs().max():.4f}." if len(too_far) else ".")
        )
    else:
        lines.append(
            f"No single mz_gap_da works for this file: peaks of the same m/z are up to "
            f"{max_within:.4f} Da apart, but peaks of different m/z can be as close as "
            f"{min_between:.4f} Da. Check these in the spectrum (fix or exclude them):"
        )
        wide = widest_gap[widest_gap >= min_between]
        lines.append(
            "  - peaks wider than the closest pair of different m/z: "
            + ", ".join(f"{nominal_mz[i]:.3f} (widest gap {g:.4f} Da)" for i, g in wide.items())
        )
        close = [
            f"{nominal_mz[nearest[k]]:.3f} / {nominal_mz[nearest[k + 1]]:.3f} ({diffs[k]:.4f} Da)"
            for k in np.where(~same & (diffs <= max_within))[0]
        ]
        lines.append("  - different m/z closer than the widest peak: " + ", ".join(close))
    return "\n".join(lines)


def load_region_pixel_matrix(
    path: Path,
    region_label: str,
    nominal_mz: np.ndarray,
    gap_da: float = MZ_GAP_DA,
    match_tol_da: float = MZ_MATCH_TOL_DA,
    width_da: np.ndarray | None = None,
) -> pd.DataFrame:
    """Reads a region file and returns a DataFrame (pixel x N nominal m/z), with columns =
    m/z strings (aligned to `nominal_mz`), plus 'Region' and 'Spot'. The intensity of each
    nominal m/z is the mean of its group's fine columns.

    With `width_da` (the average file's Interval Width per peak), fine columns are grouped by
    the peak interval that contains them; without it, by gaps (< gap_da) between consecutive
    columns, then checked against `nominal_mz` within match_tol_da.
    """
    header_idx = _find_header_row(path)
    raw = pd.read_csv(path, sep=";", skiprows=header_idx, decimal=".", index_col=0)
    raw.index.name = "Spot"

    fine_mz = raw.columns.astype(float).to_numpy()
    if width_da is not None:
        try:
            groups = _group_fine_mz_by_interval(fine_mz, nominal_mz, width_da)
        except ValueError as e:
            raise ValueError(f"{path.name}: {e}") from None
    else:
        groups = _group_fine_mz(fine_mz, gap_da)
        group_means = np.array([fine_mz[idx].mean() for idx in groups])
        if len(groups) != len(nominal_mz) or np.any(np.abs(group_means - nominal_mz) > match_tol_da):
            raise ValueError(
                f"{path.name}: found {len(groups)} fine m/z groups (mz_gap_da={gap_da}), expected "
                f"{len(nominal_mz)} matching the average file within mz_match_tol_da={match_tol_da}.\n"
                + diagnose_mz_grouping(fine_mz, nominal_mz, gap_da, match_tol_da)
            )

    values = raw.to_numpy(dtype=float)
    grouped = np.empty((values.shape[0], len(groups)), dtype=float)
    for gi, idx in enumerate(groups):
        grouped[:, gi] = values[:, idx].mean(axis=1)

    out = pd.DataFrame(grouped, columns=[f"{mz:.3f}" for mz in nominal_mz], index=raw.index)
    out.insert(0, "Region", region_label)
    return out.reset_index()


def build_pixel_dataset(
    region_files: dict[str, str],
    average_path: Path,
    base_dir: Path,
    gap_da: float = MZ_GAP_DA,
    match_tol_da: float = MZ_MATCH_TOL_DA,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    avg_df = load_average_file(base_dir / average_path)
    nominal_mz = avg_df["mz"].to_numpy()
    width_da = avg_df["width_da"].to_numpy() if "width_da" in avg_df.columns else None
    if width_da is None:
        print(f"  No 'Interval Width' column in '{average_path}': grouping fine m/z by gap (mz_gap_da={gap_da})")

    frames = []
    for label, fname in region_files.items():
        df = load_region_pixel_matrix(base_dir / fname, label, nominal_mz, gap_da, match_tol_da, width_da)
        frames.append(df)
        print(f"  {label}: {len(df)} pixels read from '{fname}'")

    combined = pd.concat(frames, ignore_index=True)
    return combined, avg_df


# ----------------------------------------------------------------------------
# Normalization: log2 transform + auto-scaling (mean centering / std scaling)
# ----------------------------------------------------------------------------

def preprocess(
    df: pd.DataFrame, mz_cols: list[str], pseudocount: float = PSEUDOCOUNT
) -> tuple[np.ndarray, pd.Series, pd.Series]:
    x = df[mz_cols].to_numpy(dtype=float)
    x_log2 = np.log2(x + pseudocount)

    mean = x_log2.mean(axis=0)
    std = x_log2.std(axis=0, ddof=1)
    std[std == 0] = 1.0  # avoids division by zero for constant variables

    x_scaled = (x_log2 - mean) / std
    return x_scaled, pd.Series(mean, index=mz_cols), pd.Series(std, index=mz_cols)


# ----------------------------------------------------------------------------
# PCA
# ----------------------------------------------------------------------------

def run_pca(x_scaled: np.ndarray, n_components: int = 10) -> PCA:
    # svd_solver="full" avoids a harmless "Accelerate" BLAS bug on macOS that produces
    # spurious warnings (divide by zero / overflow) with the default "covariance_eigh"
    # solver; the numerical results are identical between the two solvers regardless.
    pca = PCA(n_components=min(n_components, x_scaled.shape[1]), svd_solver="full")
    pca.fit(x_scaled)
    return pca


def confidence_ellipse(ax, x, y, n_std=1.96, **kwargs):
    """Draws a confidence ellipse (default ~95%) for a 2D point cloud."""
    if len(x) < 3:
        return
    cov = np.cov(x, y)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = eigvals.argsort()[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
    width, height = 2 * n_std * np.sqrt(eigvals)
    ellipse = Ellipse((np.mean(x), np.mean(y)), width, height, angle=angle, **kwargs)
    ax.add_patch(ellipse)


# ----------------------------------------------------------------------------
# Statistics on PCA scores (differences between regions)
# ----------------------------------------------------------------------------

def stats_on_scores(
    scores: np.ndarray, regions: pd.Series, n_pcs_univariate: int, n_pcs_manova: int, outdir: Path
):
    region_labels = regions.unique().tolist()

    # --- One-way ANOVA + Tukey HSD, per single PC ---
    anova_rows = []
    tukey_frames = []
    for pc in range(n_pcs_univariate):
        pc_name = f"PC{pc + 1}"
        groups = [scores[regions.values == r, pc] for r in region_labels]
        f_val, p_val = stats.f_oneway(*groups)

        # eta squared (effect size) = SS_between / SS_total
        grand_mean = scores[:, pc].mean()
        ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
        ss_total = ((scores[:, pc] - grand_mean) ** 2).sum()
        eta_sq = ss_between / ss_total if ss_total > 0 else np.nan

        anova_rows.append(
            {"PC": pc_name, "F": f_val, "p_value": p_val, "eta_squared": eta_sq}
        )

        tukey = pairwise_tukeyhsd(endog=scores[:, pc], groups=regions.values)
        tukey_df = pd.DataFrame(
            data=tukey.summary().data[1:], columns=tukey.summary().data[0]
        )
        tukey_df.insert(0, "PC", pc_name)
        tukey_frames.append(tukey_df)

    anova_df = pd.DataFrame(anova_rows)
    tukey_all = pd.concat(tukey_frames, ignore_index=True)

    anova_df.to_csv(outdir / "tables" / "anova_per_PC.csv", index=False)
    tukey_all.to_csv(outdir / "tables" / "tukey_posthoc_per_PC.csv", index=False)

    # --- Multivariate MANOVA on the first n_pcs_manova PCs ---
    manova_df = pd.DataFrame(
        scores[:, :n_pcs_manova], columns=[f"PC{i+1}" for i in range(n_pcs_manova)]
    )
    manova_df["Region"] = regions.values
    formula = " + ".join(f"PC{i+1}" for i in range(n_pcs_manova)) + " ~ Region"
    manova = MANOVA.from_formula(formula, data=manova_df)
    manova_result = manova.mv_test()
    with open(outdir / "tables" / "manova_result.txt", "w") as f:
        f.write(str(manova_result))

    print("\n--- One-way ANOVA per PC (with eta squared) ---")
    print(anova_df.to_string(index=False))
    print(
        "\nNote: with a very large number of pixels, p-values tend to be ~0 even for "
        "modest separations; use eta_squared (0=no effect, 1=total separation) to "
        "assess practical relevance."
    )

    return anova_df, tukey_all, manova_result


# ----------------------------------------------------------------------------
# Loadings: highest-impact analytes
# ----------------------------------------------------------------------------

def loadings_table(
    pca: PCA, mz_cols: list[str], avg_df: pd.DataFrame, region_files: dict, n_top: int, outdir: Path
) -> pd.DataFrame:
    loadings = pca.components_.T  # (n_variables, n_components), unit eigenvectors
    # correlation-style "loading" (structure coefficient): scaled by sqrt(eigenvalue)
    structure_coef = loadings * np.sqrt(pca.explained_variance_)

    mz_values = np.array([float(c) for c in mz_cols])
    df = pd.DataFrame(
        {
            "mz": mz_values,
            "loading_PC1": loadings[:, 0],
            "loading_PC2": loadings[:, 1],
            "structure_coef_PC1": structure_coef[:, 0],
            "structure_coef_PC2": structure_coef[:, 1],
        }
    )
    df["loading_magnitude_PC1_PC2"] = np.sqrt(df["loading_PC1"] ** 2 + df["loading_PC2"] ** 2)

    # merge with color/name and average per-region intensities from the average file (matched on mz)
    avg_indexed = avg_df.set_index("mz")
    avg_cols = [c for c in avg_indexed.columns if c.startswith("avg_")]

    avg_mz_array = avg_indexed.index.to_numpy(dtype=float)

    def nearest_avg_row(mz):
        idx = np.abs(avg_mz_array - mz).argmin()
        return avg_indexed.iloc[idx]

    extra = df["mz"].apply(nearest_avg_row)
    df = pd.concat([df, extra.reset_index(drop=True)], axis=1)

    if avg_cols:
        df["region_highest_avg_intensity"] = df[avg_cols].idxmax(axis=1).str.replace("avg_", "", regex=False)

    df = df.sort_values("loading_magnitude_PC1_PC2", ascending=False).reset_index(drop=True)
    df.to_csv(outdir / "tables" / "pca_loadings_full.csv", index=False)

    top = df.head(n_top)
    top.to_csv(outdir / "tables" / "pca_loadings_top.csv", index=False)
    print(f"\n--- Top {n_top} analytes (m/z) by impact on PC1/PC2 ---")
    print(
        top[
            ["mz", "loading_PC1", "loading_PC2", "loading_magnitude_PC1_PC2"]
            + (["region_highest_avg_intensity"] if avg_cols else [])
        ].to_string(index=False)
    )
    return df


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------

# Fixed order, never cycled: the first 6 are the original colors, so figures with up to 6 regions
# keep theirs. Slots 7-20 were picked to maximize the OKLab distance from all previous ones (every
# pair stays >= 15 Delta E under normal vision; no list this long is also safe for color blindness).
REGION_PALETTE = [
    "#1f78b4", "#e31a1c", "#33a02c", "#ff7f00", "#6a3d9a", "#a6cee3", "#ff00ff", "#004b00",
    "#69f000", "#780000", "#0000ff", "#c378b4", "#96690f", "#a500ff", "#c30096", "#ffa5ff",
    "#d2c33c", "#4ba5ff", "#0f3c69", "#00d296",
]


def region_palette(n_regions: int) -> list[str]:
    """One distinct color per region, in fixed order. Beyond the curated list, uses evenly spaced
    hues: no color repeats, but neighboring regions become harder to tell apart."""
    if n_regions <= len(REGION_PALETTE):
        return REGION_PALETTE[:n_regions]
    hues = matplotlib.colormaps["hsv"](np.linspace(0, 1, n_regions, endpoint=False))
    return [matplotlib.colors.to_hex(c) for c in hues]


def plot_scree(pca: PCA, outdir: Path):
    fig, ax = plt.subplots(figsize=(6, 4))
    n = len(pca.explained_variance_ratio_)
    ax.bar(range(1, n + 1), pca.explained_variance_ratio_ * 100, color="#1f78b4", label="% variance")
    ax.plot(
        range(1, n + 1),
        np.cumsum(pca.explained_variance_ratio_) * 100,
        color="#e31a1c",
        marker="o",
        label="% cumulative",
    )
    ax.set_xlabel("Principal component")
    ax.set_ylabel("% variance explained")
    ax.set_title("Scree plot")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "scree_plot.svg", dpi=200)
    plt.close(fig)


def plot_score(
    scores: np.ndarray,
    regions: pd.Series,
    pca: PCA,
    outdir: Path,
    pcx: int = 0,
    pcy: int = 1,
    max_points_per_region: int | None = 4000,
    seed: int = 0,
):
    region_labels = regions.unique().tolist()
    fig, ax = plt.subplots(figsize=(7, 6))
    rng = np.random.default_rng(seed)

    for i, region in enumerate(region_labels):
        mask = regions.values == region
        x, y = scores[mask, pcx], scores[mask, pcy]
        color = region_palette(len(region_labels))[i]

        confidence_ellipse(ax, x, y, n_std=1.96, facecolor=color, alpha=0.15, edgecolor=color, linewidth=1.5)

        if max_points_per_region is not None and len(x) > max_points_per_region:
            sel = rng.choice(len(x), size=max_points_per_region, replace=False)
            x_plot, y_plot = x[sel], y[sel]
        else:
            x_plot, y_plot = x, y

        ax.scatter(x_plot, y_plot, s=4, alpha=0.35, color=color, label=f"{region} (n={mask.sum()})", linewidths=0, rasterized=True)

    ax.set_xlabel(f"PC{pcx+1} ({pca.explained_variance_ratio_[pcx]*100:.1f}%)")
    ax.set_ylabel(f"PC{pcy+1} ({pca.explained_variance_ratio_[pcy]*100:.1f}%)")
    ax.set_title("PCA score plot per region (pixels = replicates)\nwith 95% confidence ellipses")
    ax.axhline(0, color="grey", linewidth=0.5)
    ax.axvline(0, color="grey", linewidth=0.5)
    leg = ax.legend(markerscale=3, fontsize=8)
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    fig.tight_layout()
    fig.savefig(outdir / "figures" / f"score_plot_PC{pcx+1}_PC{pcy+1}.svg", dpi=200)
    plt.close(fig)


def plot_loadings(df_loadings: pd.DataFrame, pca: PCA, outdir: Path, n_top: int):
    fig, ax = plt.subplots(figsize=(7.5, 7))
    colors = df_loadings["Color"].fillna("#888888") if "Color" in df_loadings.columns else "#888888"
    ax.scatter(df_loadings["loading_PC1"], df_loadings["loading_PC2"], s=10, c=colors, alpha=0.6)

    top = df_loadings.head(n_top)
    top_colors = top["Color"].fillna("#888888") if "Color" in top.columns else "#cc0000"
    ax.scatter(top["loading_PC1"], top["loading_PC2"], s=40, c=top_colors, edgecolor="black", linewidth=0.7, zorder=3)
    for _, row in top.iterrows():
        ax.annotate(
            f"{row['mz']:.3f}",
            (row["loading_PC1"], row["loading_PC2"]),
            fontsize=7,
            xytext=(3, 3),
            textcoords="offset points",
        )

    ax.axhline(0, color="grey", linewidth=0.5)
    ax.axvline(0, color="grey", linewidth=0.5)
    ax.set_xlabel(f"Loading PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"Loading PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title(f"PCA loading plot — top {n_top} analytes highlighted")
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "loading_plot.svg", dpi=200)
    plt.close(fig)

    # bar plot of top loadings for PC1 and PC2 separately
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, pc_col, title in zip(axes, ["loading_PC1", "loading_PC2"], ["PC1", "PC2"]):
        top_pc = df_loadings.reindex(df_loadings[pc_col].abs().sort_values(ascending=False).index).head(n_top)
        top_pc = top_pc.sort_values(pc_col)
        colors_pc = ["#1f78b4" if v > 0 else "#e31a1c" for v in top_pc[pc_col]]
        ax.barh([f"{mz:.3f}" for mz in top_pc["mz"]], top_pc[pc_col], color=colors_pc)
        ax.set_title(f"Top {n_top} m/z by |loading| on {title}")
        ax.set_xlabel(f"Loading {title}")
        ax.axvline(0, color="grey", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "loading_barplots.svg", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--basedir", type=str, default=".", help="Folder containing the CSV files")
    parser.add_argument("--outdir", type=str, default="pca_output", help="Output folder")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="JSON with {region_files, average_file, mz_gap_da?, mz_match_tol_da?, pseudocount?, groups?} "
        "(see msi_config.example.json). Without --config: msi_config.json in --basedir if present, "
        "otherwise the SCiLS exports in --basedir are recognized automatically.",
    )
    parser.add_argument("--top-n", type=int, default=15, help="Number of analytes (m/z) to highlight in the loadings")
    parser.add_argument(
        "--max-points-per-region",
        type=int,
        default=4000,
        help="Subsampling ONLY for rendering the score plot (statistics use all pixels)",
    )
    parser.add_argument("--n-components", type=int, default=10, help="Number of principal components to compute")
    parser.add_argument(
        "--n-pcs-univariate", type=int, default=3, help="Number of PCs to run ANOVA+Tukey on individually"
    )
    parser.add_argument("--n-pcs-manova", type=int, default=2, help="Number of PCs to use in the joint MANOVA")
    parser.add_argument(
        "--save-raw-matrix",
        action="store_true",
        help="Also save the unprocessed pixel x m/z matrix (pixel_matrix_raw.csv, can be >100MB)",
    )
    args = parser.parse_args()

    base_dir = Path(args.basedir).resolve()
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = base_dir / outdir
    (outdir / "tables").mkdir(parents=True, exist_ok=True)
    (outdir / "figures").mkdir(parents=True, exist_ok=True)

    cfg = load_run_config(args.config, base_dir)

    print("1) Reading region files and average file...")
    combined, avg_df = build_pixel_dataset(
        cfg["region_files"], cfg["average_file"], base_dir,
        gap_da=cfg["mz_gap_da"], match_tol_da=cfg["mz_match_tol_da"],
    )
    mz_cols = [c for c in combined.columns if c not in ("Region", "Spot")]
    print(f"   Total dataset: {len(combined)} pixels x {len(mz_cols)} m/z, regions: {combined['Region'].unique().tolist()}")

    if args.save_raw_matrix:
        combined.to_csv(outdir / "tables" / "pixel_matrix_raw.csv", index=False)

    print("\n2) Normalization: log2(x + %.1f) + auto-scaling (mean/std per variable)..." % cfg["pseudocount"])
    x_scaled, mean_log2, std_log2 = preprocess(combined, mz_cols, pseudocount=cfg["pseudocount"])
    pd.DataFrame({"mean_log2": mean_log2, "std_log2": std_log2}).to_csv(outdir / "tables" / "scaling_parameters.csv")

    print("\n3) PCA on the pixels (each pixel = a replicate of the region)...")
    pca = run_pca(x_scaled, n_components=args.n_components)
    scores = pca.transform(x_scaled)
    pd.DataFrame(
        scores, columns=[f"PC{i+1}" for i in range(scores.shape[1])]
    ).assign(Region=combined["Region"].values, Spot=combined["Spot"].values).to_csv(
        outdir / "tables" / "pca_scores.csv", index=False
    )
    var_ratio_df = pd.DataFrame(
        {
            "PC": [f"PC{i+1}" for i in range(len(pca.explained_variance_ratio_))],
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "cumulative_variance_ratio": np.cumsum(pca.explained_variance_ratio_),
        }
    )
    var_ratio_df.to_csv(outdir / "tables" / "pca_explained_variance.csv", index=False)
    print(var_ratio_df.head(5).to_string(index=False))

    print("\n4) Statistical analysis on PCA scores (differences between regions)...")
    stats_on_scores(scores, combined["Region"], args.n_pcs_univariate, args.n_pcs_manova, outdir)

    print("\n5) PCA loadings and identification of highest-impact analytes...")
    df_loadings = loadings_table(pca, mz_cols, avg_df, cfg["region_files"], args.top_n, outdir)

    print("\n6) Generating figures...")
    plot_scree(pca, outdir)
    plot_score(
        scores,
        combined["Region"],
        pca,
        outdir,
        pcx=0,
        pcy=1,
        max_points_per_region=args.max_points_per_region,
    )
    if scores.shape[1] > 2:
        plot_score(
            scores,
            combined["Region"],
            pca,
            outdir,
            pcx=0,
            pcy=2,
            max_points_per_region=args.max_points_per_region,
        )
    plot_loadings(df_loadings, pca, outdir, args.top_n)

    print(f"\nDone. Results in: {outdir}")


if __name__ == "__main__":
    main()
