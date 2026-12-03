"""
Like the `heatmap-replicates` command, but with an EXACT hierarchical clustering of the
pixels within each region, instead of ordering them by PC1 or by MiniBatchKMeans
sub-clusters.

Why a different library is needed: `scipy.cluster.hierarchy.linkage` computes the full
pairwise distance matrix (`pdist`) whatever the method, so it needs O(n^2) memory: over 30 GB
for a region of ~64,000 pixels.

`fastcluster.linkage_vector` instead implements, for the Euclidean-reducible methods
'single', 'centroid', 'median' and 'ward', an algorithm that works on the raw points with
O(n*d) memory: a few hundred MB at ~64,000 pixels. Time remains O(n^2) (about 100 s for a
~64,000-pixel region on a laptop), with a small constant (C++ implementation).

Note on the method: 'average' (used by the `heatmap` command on the per-region aggregates)
has no memory-saving algorithm in fastcluster. The default here is therefore 'ward'
(minimizes within-cluster variance; Euclidean, consistent with the auto-scaling), a deliberate
difference from the aggregated heatmap, required for feasibility.

Usage:
    msi-stats heatmap-replicates-clustered                  # ward (default)
    msi-stats heatmap-replicates-clustered --method single  # other methods available
    msi-stats heatmap-replicates-clustered --method centroid
    msi-stats heatmap-replicates-clustered --method median
    msi-stats heatmap-replicates-clustered --config msi_config.json

Requires: fastcluster, pandas, numpy, matplotlib, scipy. Reuses functions from the `analysis`
and `heatmap_replicates` modules.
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
        help="Configuration JSON (see msi_config.example.json). Without --config: msi_config.json in --basedir "
        "if present, otherwise the SCiLS exports in --basedir are recognized automatically.",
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
