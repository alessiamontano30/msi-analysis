"""
Comparative PCA between regions (clusters) from MS imaging (MALDI) data, SCiLS Lab style.

Each "reg seg <N> tes tot-Total Ion Count.csv" file contains, for a single region (cluster),
the intensity of many "fine" m/z columns for each pixel (row = pixel/spot). The fine columns
are grouped (variable size, not always 4) around 45 nominal m/z values: the mean of a group's
columns matches the m/z value reported in the "reg seg tutte_average.csv" file. This script:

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
       - statistical analysis on the PCA scores: one-way ANOVA + post-hoc Tukey HSD for each
         PC, and multivariate MANOVA on the first PCs, to check whether the regions separate
         in a statistically significant way (with the corresponding effect sizes, given the
         huge N of pixels that makes p-values almost always significant even for small
         differences);
       - a loading plot (PC1 vs PC2) highlighting the analytes (m/z) with the greatest impact
         on region separation, cross-referenced with the average file's per-region mean
         intensities to indicate in which region the analyte is most abundant.
  4. Saves all the tables (CSV) and figures (PNG) into an output folder.

Usage:
    python3 pca_msi_analysis.py                          # this project's pancreas sample (default)
    python3 pca_msi_analysis.py --outdir pca_output --top-n 15 --max-points-per-region 4000
    python3 pca_msi_analysis.py --config msi_config.json  # on a different MSI sample (see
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
# Default configuration (file in the same folder as the script)
# ----------------------------------------------------------------------------

DEFAULT_REGION_FILES = {
    "R1_28711": "reg seg 28711 tes tot-Total Ion Count.csv",
    "R2_44654": "reg seg 44654 tes tot-Total Ion Count.csv",
    "R3_55501": "reg seg 55501 tes tot-Total Ion Count.csv",
    "R4_64191": "reg seg 64191 tes tot-Total Ion Count.csv",
}
DEFAULT_AVERAGE_FILE = "reg seg tutte_average.csv"

MZ_GAP_DA = 0.05          # threshold (Da) to group fine columns into the same nominal m/z
MZ_MATCH_TOL_DA = 0.01    # tolerance to match a group to the average file's nominal m/z
PSEUDOCOUNT = 1.0         # additive constant before log2, to handle intensity = 0


def load_run_config(config_path: str | Path | None, base_dir: Path) -> dict:
    """Loads the run configuration: region -> file mapping, average file, m/z thresholds.

    Without --config (config_path=None), uses the hardcoded defaults above for this
    project's pancreas sample — unchanged behavior for the already-validated scripts.
    To reuse the workflow on a different MSI sample, copy `msi_config.example.json`,
    update 'region_files' (label -> region CSV file name) and 'average_file', and pass
    the new file with --config. 'mz_gap_da', 'mz_match_tol_da' and 'pseudocount' are
    optional in the JSON: if absent, this sample's same defaults are used.
    """
    if config_path is None:
        return {
            "region_files": DEFAULT_REGION_FILES,
            "average_file": DEFAULT_AVERAGE_FILE,
            "mz_gap_da": MZ_GAP_DA,
            "mz_match_tol_da": MZ_MATCH_TOL_DA,
            "pseudocount": PSEUDOCOUNT,
        }
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = base_dir / config_path
    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)
    return {
        "region_files": cfg["region_files"],
        "average_file": cfg["average_file"],
        "mz_gap_da": cfg.get("mz_gap_da", MZ_GAP_DA),
        "mz_match_tol_da": cfg.get("mz_match_tol_da", MZ_MATCH_TOL_DA),
        "pseudocount": cfg.get("pseudocount", PSEUDOCOUNT),
    }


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
    region, SCiLS color and name (if annotated)."""
    header_idx = _find_header_row(path)
    df = pd.read_csv(path, sep=";", skiprows=header_idx, decimal=".")
    df = df.rename(columns={"m/z": "mz"})
    avg_cols = [c for c in df.columns if c.startswith("Average intensity")]
    rename = {}
    for c in avg_cols:
        # "Average intensity (Peak Area) - reg seg 28711 tes tot - Total Ion Count" -> "28711"
        token = c.split(" - ")[1].replace("reg seg", "").replace("tes tot", "").strip()
        rename[c] = f"avg_{token}"
    df = df.rename(columns=rename)
    keep = ["mz", "Color", "Name"] + list(rename.values())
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


def load_region_pixel_matrix(
    path: Path,
    region_label: str,
    nominal_mz: np.ndarray,
    gap_da: float = MZ_GAP_DA,
    match_tol_da: float = MZ_MATCH_TOL_DA,
) -> pd.DataFrame:
    """Reads a region file and returns a DataFrame (pixel x N nominal m/z), with columns =
    m/z strings (aligned to `nominal_mz`), plus 'Region' and 'Spot'. The intensity of each
    nominal m/z is the mean of its group's fine columns.
    """
    header_idx = _find_header_row(path)
    raw = pd.read_csv(path, sep=";", skiprows=header_idx, decimal=".", index_col=0)
    raw.index.name = "Spot"

    fine_mz = raw.columns.astype(float).to_numpy()
    groups = _group_fine_mz(fine_mz, gap_da)

    if len(groups) != len(nominal_mz):
        raise ValueError(
            f"{path.name}: found {len(groups)} fine m/z groups, expected {len(nominal_mz)} "
            f"(from the average file). Check mz_gap_da."
        )

    values = raw.to_numpy(dtype=float)
    grouped = np.empty((values.shape[0], len(groups)), dtype=float)
    for gi, idx in enumerate(groups):
        group_mean_mz = fine_mz[idx].mean()
        if abs(group_mean_mz - nominal_mz[gi]) > match_tol_da:
            raise ValueError(
                f"{path.name}: group {gi} has mean m/z {group_mean_mz:.4f}, "
                f"which does not match the expected nominal value {nominal_mz[gi]:.4f}."
            )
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

    frames = []
    for label, fname in region_files.items():
        df = load_region_pixel_matrix(base_dir / fname, label, nominal_mz, gap_da, match_tol_da)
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

REGION_PALETTE = ["#1f78b4", "#e31a1c", "#33a02c", "#ff7f00", "#6a3d9a", "#a6cee3"]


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
        color = REGION_PALETTE[i % len(REGION_PALETTE)]

        confidence_ellipse(ax, x, y, n_std=1.96, facecolor=color, alpha=0.15, edgecolor=color, linewidth=1.5)

        if max_points_per_region is not None and len(x) > max_points_per_region:
            sel = rng.choice(len(x), size=max_points_per_region, replace=False)
            x_plot, y_plot = x[sel], y[sel]
        else:
            x_plot, y_plot = x, y

        ax.scatter(x_plot, y_plot, s=4, alpha=0.35, color=color, label=f"{region} (n={mask.sum()})", linewidths=0)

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
        help="JSON with {region_files, average_file, mz_gap_da?, mz_match_tol_da?, pseudocount?} to "
        "reuse the workflow on a sample different from this pancreas one (see msi_config.example.json). "
        "Without --config, uses this sample's defaults (unchanged behavior).",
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
