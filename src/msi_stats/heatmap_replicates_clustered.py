"""
Like the `heatmap-replicates` command, but with a true EXACT hierarchical clustering (not
approximated) of the pixels within each region, instead of ordering by PC1 or the
MiniBatchKMeans sub-clustering.

Why a different library is needed: `scipy.cluster.hierarchy.linkage` always calls `pdist()`
internally, regardless of the chosen method (verified by reading the scipy 1.15 source) —
so it ALWAYS requires O(n^2) memory. For the largest region in this dataset (64,201 pixels),
that would need over 30 GB just for the distance matrix, but this machine has 24 GB total:
not feasible.

`fastcluster.linkage_vector` (pip install fastcluster) instead implements an algorithm that,
for the Euclidean-reducible methods 'single', 'centroid', 'median', 'ward', works directly on
the raw points (not on a precomputed distance matrix) and uses O(n*d) memory instead of
O(n^2): tested on this data, it stays at a few hundred MB even at 64,201 pixels, versus tens
of GB with scipy. Time remains O(n^2) (about 100s for the 64,201-pixel region, ~4 minutes
total for the 4 regions), but the constant is small (C++ implementation).

Note on the method: 'average' (used in the `heatmap` command for per-region aggregation) does NOT
have an equivalent memory-saving algorithm in fastcluster — only single/centroid/median/ward
have one. For an EXACT clustering of all pixels at this scale, the default is therefore 'ward'
(minimizes within-cluster variance, Euclidean like the auto-scaling already used, standard in
the omics/mass-spectrometry literature) rather than 'average'. This is a deliberate method
change compared to the project's other heatmaps, required for computational feasibility.

Usage:
    msi-stats heatmap-replicates-clustered                  # ward (default)
    msi-stats heatmap-replicates-clustered --method single  # other methods available
    msi-stats heatmap-replicates-clustered --method centroid
    msi-stats heatmap-replicates-clustered --method median
    msi-stats heatmap-replicates-clustered --config msi_config.json  # on a different
                                                                     # sample (see
                                                                     # msi_config.example.json)

Requires: fastcluster, pandas, numpy, matplotlib, scipy. Reuses functions from the `analysis`
and `heatmap_replicates` modules without modifying them.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import fastcluster
from scipy.cluster.hierarchy import leaves_list

from .analysis import (
    build_pixel_dataset,
    preprocess,
    load_run_config,
    resolve_input_table,
)
from .heatmap_replicates import plot_replicate_heatmap


def order_by_true_clustering(
    scaled_df: pd.DataFrame, mz_cols: list[str], method: str, region_order: list[str]
) -> np.ndarray:
    order_chunks = []
    for region in region_order:
        mask = (scaled_df["Region"] == region).to_numpy()
        idx = np.flatnonzero(mask)
        x = scaled_df.loc[mask, mz_cols].to_numpy()

        print(f"   {region}: clustering {len(idx)} pixels (fastcluster, method='{method}')...")
        t0 = time.time()
        z = fastcluster.linkage_vector(x, method=method, metric="euclidean")
        leaf_order = leaves_list(z)
        order_chunks.append(idx[leaf_order])
        print(f"      done in {time.time() - t0:.1f}s")

    return np.concatenate(order_chunks)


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
    parser.add_argument("--method", choices=["ward", "single", "centroid", "median"], default="ward")
    parser.add_argument("--top-loadings", type=str, default=None, help="Default: <outdir>/tables/pca_loadings_top.csv, written by the `analyze` command.")
    parser.add_argument("--n-top", type=int, default=15)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--figwidth", type=float, default=16.0)
    args = parser.parse_args()

    base_dir = Path(args.basedir).resolve()
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = base_dir / outdir
    (outdir / "figures").mkdir(parents=True, exist_ok=True)

    print("1) Reading top analytes from the PCA loadings (for highlighting)...")
    top_loadings = pd.read_csv(
        resolve_input_table(args.top_loadings, "pca_loadings_top.csv", base_dir, outdir)
    ).head(args.n_top)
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

    print(f"\n3) EXACT hierarchical clustering within region (fastcluster, method='{args.method}')...")
    t_total = time.time()
    order = order_by_true_clustering(scaled_df, mz_cols, args.method, region_order)
    print(f"   Total: {time.time() - t_total:.1f}s")

    print("\n4) Generating heatmap...")
    out_path = outdir / "figures" / f"heatmap_replicates_trueclust_{args.method}.svg"
    plot_replicate_heatmap(
        scaled_df,
        mz_cols,
        order,
        region_order,
        top_mz_set,
        args.n_top,
        f"exact hierarchical clustering within region ({args.method}, fastcluster)",
        out_path,
        args.dpi,
        args.figwidth,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
