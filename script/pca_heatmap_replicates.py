"""
m/z x pixel heatmap WITHOUT per-region aggregation (no median/mean): each pixel stays an
individual column. Extends `pca_heatmap.py` (which instead collapses each region to a single
column) for anyone who needs to see all the raw replicates, not a summary.

Scale of the problem: the 4 regions have 28,721 / 44,664 / 55,511 / 64,201 pixels respectively
(~193,097 total). Classic hierarchical clustering on the columns (as `pca_heatmap.py` does on
the 4 aggregated columns) requires an O(n^2) pairwise distance matrix: for the largest region,
that would need over 16 GB just for the distances — not feasible. Because of this, the columns
are NOT clustered; they are instead ORDERED within each region using two alternative methods,
both based on the same pixel x m/z matrix (log2 + auto-scaling) used for PCA:

  --order-method pc1      Orders pixels by their PC1 score (from
                           pca_output/tables/pca_scores.csv, already computed and validated).
                           Zero extra computation, reflects the axis of maximum variance
                           already identified by PCA.
  --order-method kmeans   Scalable sub-clustering: MiniBatchKMeans (default 50 mini-clusters
                           per region) on the scaled matrix, then the mini-clusters are
                           ordered among themselves via hierarchical clustering on the
                           centroids (few elements -> feasible), and the pixels within each
                           mini-cluster are ordered by distance to the centroid. Closer to a
                           true pixel-by-pixel clustering, at a somewhat higher computational
                           cost.
  --order-method both     (default) generates both figures, for comparison.

The regions remain contiguous and are separated by a vertical line and a color band at the
top (same palette used in the PCA score plot). The 45 m/z are in ascending nominal order (no
row clustering: with only 45 rows, m/z order is already the most readable for a chemist
anyway).

Note on resolution: at print/screen sizes it's not possible to show ~193,000 columns 1:1
(it would require hundreds of inches of width). The image uses the full, non-aggregated raw
data, but multiple pixel-columns get compressed into each column of the final image.

Usage:
    python3 pca_heatmap_replicates.py                          # both methods (default)
    python3 pca_heatmap_replicates.py --order-method pc1
    python3 pca_heatmap_replicates.py --order-method kmeans --n-clusters 50
    python3 pca_heatmap_replicates.py --config msi_config.json  # on a different sample (see
                                                                  # msi_config.example.json)

Requires: pandas, numpy, matplotlib, scikit-learn, scipy (in addition to pca_msi_analysis.py in
the same folder). Does not modify or overwrite `pca_heatmap.py`.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from sklearn.cluster import MiniBatchKMeans
from scipy.cluster.hierarchy import linkage, leaves_list

from pca_msi_analysis import (
    REGION_PALETTE,
    build_pixel_dataset,
    preprocess,
    load_run_config,
)

# Same visual identity as pca_heatmap.py
DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#2a78d6", "#f0efec", "#e34948"], N=256
)
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"


def order_by_pc1(scaled_df: pd.DataFrame, pca_scores_path: Path, region_order: list[str]) -> np.ndarray:
    scores = pd.read_csv(pca_scores_path, usecols=["PC1", "Region", "Spot"])
    merged = scaled_df[["Region", "Spot"]].merge(
        scores, on=["Region", "Spot"], how="left", suffixes=("", "_score")
    )
    merged["Region"] = pd.Categorical(merged["Region"], categories=region_order, ordered=True)
    merged["_orig_pos"] = np.arange(len(merged))
    merged = merged.sort_values(["Region", "PC1"])
    return merged["_orig_pos"].to_numpy()


def order_by_kmeans(
    scaled_df: pd.DataFrame, mz_cols: list[str], n_clusters: int, region_order: list[str], seed: int = 0
):
    order_chunks = []
    for region in region_order:
        mask = (scaled_df["Region"] == region).to_numpy()
        idx = np.flatnonzero(mask)
        x = scaled_df.loc[mask, mz_cols].to_numpy()

        k = max(2, min(n_clusters, len(idx) // 50))
        # On macOS with "Accelerate" BLAS, MiniBatchKMeans' internal matmul produces spurious
        # warnings (divide by zero / overflow) without corrupting the result — the same
        # harmless bug already documented for PCA in pca_msi_analysis.py (verified: centroids
        # have no NaN/Inf, all clusters are populated).
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
            km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=10, batch_size=2048).fit(x)
        labels = km.labels_
        centroids = km.cluster_centers_

        link = linkage(centroids, method="average", metric="euclidean")
        leaf_order = leaves_list(link)
        cluster_rank = np.empty(k, dtype=int)
        cluster_rank[leaf_order] = np.arange(k)

        dist_to_centroid = np.linalg.norm(x - centroids[labels], axis=1)
        chunk = pd.DataFrame(
            {
                "orig_pos": idx,
                "cluster_id": labels,
                "cluster_rank": cluster_rank[labels],
                "dist_to_centroid": dist_to_centroid,
            }
        ).sort_values(["cluster_rank", "dist_to_centroid"])
        order_chunks.append(chunk["orig_pos"].to_numpy())
        print(f"   {region}: {k} mini-clusters (MiniBatchKMeans)")

    order = np.concatenate(order_chunks)
    return order


def plot_replicate_heatmap(
    scaled_df: pd.DataFrame,
    mz_cols: list[str],
    order: np.ndarray,
    region_order: list[str],
    top_mz_set: set[str],
    n_top: int,
    title_suffix: str,
    out_path: Path,
    dpi: int,
    figwidth: float,
):
    ordered = scaled_df.iloc[order]
    data = ordered[mz_cols].to_numpy().T  # rows = m/z, columns = pixels
    regions_seq = ordered["Region"].to_numpy()

    vmax = np.nanpercentile(np.abs(data), 99)  # robust: a few outlier pixels won't crush the scale
    n_pixels = data.shape[1]

    # region boundaries (column index where each region starts) for lines/labels
    boundaries = [0]
    for i in range(1, n_pixels):
        if regions_seq[i] != regions_seq[i - 1]:
            boundaries.append(i)
    boundaries.append(n_pixels)

    region_colors = dict(zip(region_order, REGION_PALETTE))
    band = np.zeros((1, n_pixels, 3))
    for start, end, region in zip(boundaries[:-1], boundaries[1:], [regions_seq[b] for b in boundaries[:-1]]):
        rgb = matplotlib.colors.to_rgb(region_colors[region])
        band[0, start:end, :] = rgb

    plt.rcParams["font.family"] = "sans-serif"
    row_h = 0.22
    fig_h = row_h * len(mz_cols) + 3.2
    fig = plt.figure(figsize=(figwidth, fig_h), facecolor=SURFACE)

    band_h = 0.35 / fig_h
    band_bottom = 0.90
    heat_top = band_bottom - 0.01
    heat_bottom = 0.10
    left, width = 0.10, 0.80

    ax_band = fig.add_axes([left, band_bottom, width, band_h])
    ax_heat = fig.add_axes([left, heat_bottom, width, heat_top - heat_bottom])
    ax_cbar = fig.add_axes([0.32, 0.965, 0.4, 0.014])

    ax_band.imshow(band, aspect="auto", interpolation="nearest")
    ax_band.set_xlim(0, n_pixels)
    ax_band.axis("off")
    for b in boundaries[1:-1]:
        ax_band.axvline(b, color=SURFACE, linewidth=1.5)

    im = ax_heat.imshow(
        data, aspect="auto", interpolation="nearest", cmap=DIVERGING_CMAP, vmin=-vmax, vmax=vmax
    )
    for b in boundaries[1:-1]:
        ax_heat.axvline(b - 0.5, color=SURFACE, linewidth=1.0)

    ax_heat.set_yticks(range(len(mz_cols)))
    ax_heat.set_yticklabels(mz_cols, fontsize=8)
    for label in ax_heat.get_yticklabels():
        if label.get_text() in top_mz_set:
            label.set_color("#e34948")
            label.set_fontweight("bold")
        else:
            label.set_color(INK)
    ax_heat.tick_params(axis="y", colors=MUTED, length=0)
    ax_heat.set_xticks([])
    ax_heat.set_xlabel(f"pixels (n={n_pixels}, ordered by region)", color=INK, fontsize=9)
    ax_heat.set_ylabel("m/z", color=INK)
    for spine in ax_heat.spines.values():
        spine.set_color(GRID)

    cbar = fig.colorbar(
        ScalarMappable(norm=im.norm, cmap=DIVERGING_CMAP), cax=ax_cbar, orientation="horizontal"
    )
    cbar.set_label("z-score (log2 + auto-scaling), per pixel", color=INK, fontsize=8)
    cbar.ax.tick_params(labelsize=7, colors=MUTED)

    legend_handles = [
        plt.Line2D([0], [0], marker="s", linestyle="", markersize=10, markerfacecolor=c, markeredgecolor="none")
        for c in region_colors.values()
    ]
    legend_handles += [
        plt.Line2D([0], [0], marker="", linestyle=""),
        plt.Line2D([0], [0], marker="s", linestyle="", markersize=10, markerfacecolor="#e34948", markeredgecolor="none"),
    ]
    legend_labels = list(region_colors.keys()) + ["", f"top {n_top} PCA loadings"]
    fig.legend(
        legend_handles,
        legend_labels,
        title="Cluster (region)",
        loc="upper left",
        bbox_to_anchor=(0.92, 0.88),
        frameon=False,
        fontsize=8,
        title_fontsize=9,
        labelcolor=INK,
    )

    fig.suptitle(f"Per-pixel heatmap (all replicates) — {title_suffix}", y=0.99, color=INK)
    fig.savefig(out_path, dpi=dpi, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"   Heatmap saved to: {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--basedir", type=str, default=".")
    parser.add_argument("--outdir", type=str, default="pca_output")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Configuration JSON (see msi_config.example.json) to reuse the script on a "
        "sample different from this pancreas one. Without --config, uses this sample's defaults.",
    )
    parser.add_argument(
        "--order-method", choices=["pc1", "kmeans", "both"], default="both",
        help="'pc1' = order by PC1 score; 'kmeans' = scalable sub-clustering; 'both' = both (default)",
    )
    parser.add_argument("--n-clusters", type=int, default=50, help="Mini-clusters per region (only for --order-method kmeans)")
    parser.add_argument("--pca-scores", type=str, default="pca_output/tables/pca_scores.csv")
    parser.add_argument("--top-loadings", type=str, default="pca_output/tables/pca_loadings_top.csv")
    parser.add_argument("--n-top", type=int, default=15)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--figwidth", type=float, default=16.0)
    args = parser.parse_args()

    base_dir = Path(args.basedir).resolve()
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = base_dir / outdir
    (outdir / "figures").mkdir(parents=True, exist_ok=True)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)

    print("1) Reading top analytes from the PCA loadings (for highlighting)...")
    top_loadings = pd.read_csv(args.top_loadings).head(args.n_top)
    top_mz_set = set(f"{mz:.3f}" for mz in top_loadings["mz"].to_numpy())

    cfg = load_run_config(args.config, base_dir)
    region_order = list(cfg["region_files"].keys())

    print("\n2) Rebuilding the pixel x m/z matrix and normalizing (log2 + auto-scaling)...")
    combined, avg_df = build_pixel_dataset(
        cfg["region_files"], cfg["average_file"], base_dir,
        gap_da=cfg["mz_gap_da"], match_tol_da=cfg["mz_match_tol_da"],
    )
    mz_cols = [c for c in combined.columns if c not in ("Region", "Spot")]
    x_scaled, _, _ = preprocess(combined, mz_cols, pseudocount=cfg["pseudocount"])

    scaled_df = pd.DataFrame(x_scaled, columns=mz_cols)
    scaled_df["Region"] = combined["Region"].values
    scaled_df["Spot"] = combined["Spot"].values

    methods = ["pc1", "kmeans"] if args.order_method == "both" else [args.order_method]

    for method in methods:
        print(f"\n3) Ordering columns (pixels) with method '{method}'...")
        if method == "pc1":
            pca_scores_path = Path(args.pca_scores)
            if not pca_scores_path.is_absolute():
                pca_scores_path = base_dir / pca_scores_path
            order = order_by_pc1(scaled_df, pca_scores_path, region_order)
            title_suffix = "ordered by PC1 score within region"
            out_name = "heatmap_replicates_pc1order.svg"
        else:
            order = order_by_kmeans(scaled_df, mz_cols, args.n_clusters, region_order)
            title_suffix = f"MiniBatchKMeans sub-clustering within region (k={args.n_clusters}/region)"
            out_name = "heatmap_replicates_kmeans.svg"

        print("4) Generating heatmap (imshow, no clustering on the columns)...")
        plot_replicate_heatmap(
            scaled_df,
            mz_cols,
            order,
            region_order,
            top_mz_set,
            args.n_top,
            title_suffix,
            outdir / "figures" / out_name,
            args.dpi,
            args.figwidth,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
