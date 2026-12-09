"""
t-SNE (non-linear 2D embedding) of the pixels, on the same pixel x m/z matrix and
normalization (log2 + auto-scaling) as the `analyze` command, to compare the region
separation with a non-linear method instead of PCA alone.

Scale: scikit-learn's t-SNE ('barnes_hut') scales roughly as O(n log n). On a synthetic
45-dimensional benchmark: 12,000 points in 16 s, 40,000 in 58 s (~550 MB peak RAM), ~5 minutes
for ~193,000; about an hour for ~1 million pixels. The default uses every pixel;
--max-points-per-region gives a faster run (stratified subsampling per region, as for the
PCA score plot).

Interpretive note: t-SNE preserves local neighborhoods, not global distances, so distances in
t-SNE space are not proportional to distances in the original space. Use it to see whether
the regions are compact/separated in a non-linear sense, not for quantitative statements (for
those, the PCA statistics of the `analyze` command).

Usage:
    msi-stats tsne                                   # all pixels (default)
    msi-stats tsne --max-points-per-region 4000       # faster subsample
    msi-stats tsne --perplexity 50
    msi-stats tsne --config msi_config.json

Requires: pandas, numpy, scikit-learn, matplotlib.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

from .analysis import (
    region_palette,
    build_pixel_dataset,
    preprocess,
    confidence_ellipse,
    load_run_config,
)


def stratified_subsample(
    combined: pd.DataFrame, max_points_per_region: int | None, seed: int
) -> np.ndarray:
    """Returns the row indices to use: all of them if max_points_per_region is None,
    otherwise a random subsample stratified by region (same criterion used for rendering
    the PCA score plot)."""
    if max_points_per_region is None:
        return np.arange(len(combined))

    rng = np.random.default_rng(seed)
    chunks = []
    for region in combined["Region"].unique():
        idx = np.flatnonzero((combined["Region"] == region).to_numpy())
        if len(idx) > max_points_per_region:
            idx = rng.choice(idx, size=max_points_per_region, replace=False)
        chunks.append(idx)
    return np.sort(np.concatenate(chunks))


def plot_tsne(
    embedding: np.ndarray, regions: pd.Series, outdir: Path, perplexity: float, n_points: int
):
    region_labels = regions.unique().tolist()
    fig, ax = plt.subplots(figsize=(7.5, 6.5))

    for i, region in enumerate(region_labels):
        mask = regions.values == region
        x, y = embedding[mask, 0], embedding[mask, 1]
        color = region_palette(len(region_labels))[i]
        confidence_ellipse(ax, x, y, n_std=1.96, facecolor=color, alpha=0.15, edgecolor=color, linewidth=1.5)
        ax.scatter(x, y, s=4, alpha=0.35, color=color, label=f"{region} (n={mask.sum()})", linewidths=0, rasterized=True)

    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title(
        f"t-SNE per region (perplexity={perplexity:.0f}, n={n_points} pixels)\n"
        "ellipses are only a visual guide — distances in this space are not linear"
    )
    leg = ax.legend(markerscale=3, fontsize=8)
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "tsne_scatter.svg", dpi=200, bbox_inches="tight")
    plt.close(fig)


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
    parser.add_argument(
        "--max-points-per-region",
        type=int,
        default=None,
        help="Subsample each region to at most N pixels before t-SNE (faster). "
        "Default: None = use all pixels (~5 minutes for ~200,000 pixels).",
    )
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--learning-rate", type=str, default="auto")
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    base_dir = Path(args.basedir).resolve()
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = base_dir / outdir
    (outdir / "figures").mkdir(parents=True, exist_ok=True)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)

    cfg = load_run_config(args.config, base_dir)

    print("1) Rebuilding the pixel x m/z matrix and normalizing (log2 + auto-scaling)...")
    combined, avg_df = build_pixel_dataset(
        cfg["region_files"], cfg["average_file"], base_dir,
        gap_da=cfg["mz_gap_da"], match_tol_da=cfg["mz_match_tol_da"],
    )
    mz_cols = [c for c in combined.columns if c not in ("Region", "Spot")]
    x_scaled, _, _ = preprocess(combined, mz_cols, pseudocount=cfg["pseudocount"])

    print("\n2) Selecting pixels...")
    idx = stratified_subsample(combined, args.max_points_per_region, args.seed)
    x_sub = x_scaled[idx]
    regions_sub = combined["Region"].iloc[idx].reset_index(drop=True)
    print(f"   {len(idx)} pixels selected out of {len(combined)} total "
          f"({'all' if args.max_points_per_region is None else f'max {args.max_points_per_region}/region'})")

    print(f"\n3) t-SNE (perplexity={args.perplexity}, max_iter={args.max_iter})...")
    t0 = time.time()
    tsne = TSNE(
        n_components=2,
        perplexity=args.perplexity,
        learning_rate=args.learning_rate,
        max_iter=args.max_iter,
        init="pca",
        random_state=args.seed,
        n_jobs=-1,
    )
    embedding = tsne.fit_transform(x_sub)
    print(f"   Done in {time.time() - t0:.1f}s")

    print("\n4) Saving results...")
    out_df = pd.DataFrame(embedding, columns=["tsne1", "tsne2"])
    out_df["Region"] = regions_sub.values
    out_df["Spot"] = combined["Spot"].iloc[idx].reset_index(drop=True).values
    out_df.to_csv(outdir / "tables" / "tsne_embedding.csv", index=False)

    plot_tsne(embedding, regions_sub, outdir, args.perplexity, len(idx))

    print(f"\nDone. Embedding: {outdir / 'tables' / 'tsne_embedding.csv'}")
    print(f"Figure: {outdir / 'figures' / 'tsne_scatter.svg'}")


if __name__ == "__main__":
    main()
