"""
UMAP (non-linear 2D embedding) on the pixels of the same MSI dataset used by
`pca_msi_analysis.py` — same pixel x m/z matrix, same normalization (log2 + auto-scaling),
with associated statistics to quantify the embedding's quality and the separation between
regions within it.

Why in addition to `pca_msi_tsne.py`: UMAP and t-SNE are both non-linear methods, but UMAP
better preserves global structure (relative distances between clusters, not just local
neighborhoods) and is much more scalable. Verified empirically on this machine before writing
the script, on synthetic 45-dimensional data (same dimensionality as this dataset): n=100,000
-> 41s, n=193,000 (the whole dataset) -> 77s, ~2.7 GB peak RAM. Because of this, unlike t-SNE
(~5 minutes, already close to its limit), the default here ALWAYS uses all pixels, with no
need to subsample for the fit itself to be feasible.

Interpretive note (same caveat already documented for t-SNE): distances in UMAP space are not
directly proportional to distances in the original space — useful to visually inspect cluster
compactness/separation, but for quantitative statements like "region X is Y times farther than
region Z" the statistics already done on PCA remain valid (ANOVA/Tukey HSD/MANOVA in
pca_msi_analysis.py).

Associated statistics computed here (unlike pca_msi_tsne.py, which is visualization only):
1. Trustworthiness (sklearn.manifold.trustworthiness): how faithful the 2D embedding is to the
   local neighborhood in the original 45-dimensional space (1.0 = no false neighbors
   introduced by the projection). This is a diagnostic about the PROJECTION, not about the
   regions. Requires an O(n^2) distance matrix — computed on a subsample
   (--stats-sample-size, default 5000 pixels), not the whole dataset.
2. Silhouette score (sklearn.metrics.silhouette_score/silhouette_samples): how compact and
   separated the regions look IN UMAP 2D SPACE — also on a subsample, for the same O(n^2)
   reason. A global mean value and a per-region one are reported.
3. Region-separation test on the UMAP1/UMAP2 coordinates, with FDR and effect size: same
   Kruskal-Wallis/ANOVA + Benjamini-Hochberg + eta^2-H framework already validated in
   `pca_msi_fdr.py` (function `per_analyte_test`, reused unmodified, treating umap1/umap2 as
   if they were two "analytes"), but applied to PSEUDO-REPLICATES (per-region MiniBatchKMeans
   sub-clusters via `build_pseudobulk`, reused unmodified from `pca_msi_fdr_pseudobulk.py`)
   instead of raw pixels. Reason: on raw pixels, the p/q-value saturates to 0 due to
   pseudo-replication (the same phenomenon already documented and solved for the per-analyte
   test on m/z) — here the already-honest version is applied from the start.

Usage:
    python3 pca_msi_umap.py                                   # all pixels (default)
    python3 pca_msi_umap.py --n-neighbors 30 --min-dist 0.3
    python3 pca_msi_umap.py --max-points-per-region 4000       # faster subsample
    python3 pca_msi_umap.py --config msi_config.json           # on a different sample

Requires: pandas, numpy, scikit-learn, scipy, statsmodels, matplotlib, umap-learn (in addition
to pca_msi_analysis.py, pca_msi_tsne.py, pca_msi_fdr.py and pca_msi_fdr_pseudobulk.py in the
same folder, whose functions it reuses without modifying them).
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import trustworthiness
from sklearn.metrics import silhouette_score, silhouette_samples
import umap

from pca_msi_analysis import (
    REGION_PALETTE,
    build_pixel_dataset,
    preprocess,
    confidence_ellipse,
    load_run_config,
)
from pca_msi_tsne import stratified_subsample
from pca_msi_fdr import per_analyte_test
from pca_msi_fdr_pseudobulk import build_pseudobulk


def plot_umap(
    embedding: np.ndarray, regions: pd.Series, outdir: Path, n_neighbors: int, min_dist: float, n_points: int
):
    region_labels = regions.unique().tolist()
    fig, ax = plt.subplots(figsize=(7.5, 6.5))

    for i, region in enumerate(region_labels):
        mask = regions.values == region
        x, y = embedding[mask, 0], embedding[mask, 1]
        color = REGION_PALETTE[i % len(REGION_PALETTE)]
        confidence_ellipse(ax, x, y, n_std=1.96, facecolor=color, alpha=0.15, edgecolor=color, linewidth=1.5)
        ax.scatter(x, y, s=4, alpha=0.35, color=color, label=f"{region} (n={mask.sum()})", linewidths=0)

    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title(
        f"UMAP per region (n_neighbors={n_neighbors}, min_dist={min_dist:.2f}, n={n_points} pixels)\n"
        "ellipses are only a visual guide — distances in this space are not linear"
    )
    leg = ax.legend(markerscale=3, fontsize=8)
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "umap_scatter.svg", dpi=200, bbox_inches="tight")
    plt.close(fig)


def embedding_quality_metrics(
    x_scaled: np.ndarray, embedding: np.ndarray, regions: pd.Series, n_neighbors: int,
    sample_size: int, seed: int,
) -> tuple[dict, pd.DataFrame]:
    """Trustworthiness of the projection + global/per-region silhouette, on a subsample
    (both metrics require an O(n^2) distance matrix)."""
    rng = np.random.default_rng(seed)
    n = len(embedding)
    sub_idx = rng.choice(n, size=min(sample_size, n), replace=False)

    tw = trustworthiness(x_scaled[sub_idx], embedding[sub_idx], n_neighbors=n_neighbors)

    sil_samples = silhouette_samples(embedding[sub_idx], regions.iloc[sub_idx])
    sil_global = float(np.mean(sil_samples))
    sil_by_region = (
        pd.DataFrame({"Region": regions.iloc[sub_idx].values, "silhouette": sil_samples})
        .groupby("Region")["silhouette"].mean()
        .reset_index()
    )

    summary = {
        "n_stats_samples": len(sub_idx),
        "trustworthiness": tw,
        "silhouette_global": sil_global,
    }
    return summary, sil_by_region


def region_separation_test(
    embedding: np.ndarray, regions: pd.Series, region_order: list[str], n_clusters: int,
    stat: str, test: str, alpha: float, seed: int,
) -> pd.DataFrame:
    """Kruskal-Wallis/ANOVA + FDR + effect size test on umap1/umap2, on pseudo-replicates
    (per-region MiniBatchKMeans sub-clusters) instead of raw pixels — same
    anti-pseudo-replication reasoning already validated in pca_msi_fdr_pseudobulk.py."""
    # per_analyte_test/build_pseudobulk come from pca_msi_fdr(_pseudobulk).py and were designed
    # for m/z columns: the result's "mz" column gets converted to float, so the columns here
    # must have numeric names ("1"/"2") instead of "umap1"/"umap2"; remapped at the end.
    axis_names = {1.0: "umap1", 2.0: "umap2"}
    umap_df = pd.DataFrame(embedding, columns=["1", "2"])
    umap_df["Region"] = regions.values

    pseudobulk_df = build_pseudobulk(umap_df, ["1", "2"], region_order, n_clusters, stat, seed)
    df = per_analyte_test(pseudobulk_df, ["1", "2"], test)
    df = df.rename(columns={"mz": "axis"})
    df["axis"] = df["axis"].map(axis_names)
    return df.sort_values("axis").reset_index(drop=True)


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
        "--max-points-per-region",
        type=int,
        default=None,
        help="Subsample each region to at most N pixels before UMAP. "
        "Default: None = use all pixels (feasible, ~1-2 minutes on this dataset).",
    )
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--min-dist", type=float, default=0.1)
    parser.add_argument("--metric", type=str, default="euclidean")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--stats-sample-size", type=int, default=5000,
        help="Number of pixels subsampled for trustworthiness and silhouette (O(n^2) metrics)",
    )
    parser.add_argument(
        "--n-clusters", type=int, default=50,
        help="Pseudo-replicates (MiniBatchKMeans sub-clusters) per region, for the separation test",
    )
    parser.add_argument(
        "--pseudobulk-stat", choices=["median", "mean"], default="median",
        help="Aggregation statistic per sub-cluster in the separation test",
    )
    parser.add_argument("--test", choices=["kruskal", "anova"], default="kruskal")
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    base_dir = Path(args.basedir).resolve()
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = base_dir / outdir
    (outdir / "figures").mkdir(parents=True, exist_ok=True)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)

    cfg = load_run_config(args.config, base_dir)
    region_order = list(cfg["region_files"].keys())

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

    print(f"\n3) UMAP (n_neighbors={args.n_neighbors}, min_dist={args.min_dist}, metric='{args.metric}')...")
    t0 = time.time()
    with warnings.catch_warnings():
        # random_state fixed for reproducibility -> umap-learn forces n_jobs=1 and reports it
        # with a UserWarning; this is the intended behavior, not a problem (see the project
        # notes on harmless warnings already documented for PCA/KMeans on this machine).
        warnings.filterwarnings("ignore", category=UserWarning, module="umap")
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=args.n_neighbors,
            min_dist=args.min_dist,
            metric=args.metric,
            random_state=args.seed,
            n_jobs=1,
        )
        embedding = reducer.fit_transform(x_sub)
    print(f"   Done in {time.time() - t0:.1f}s")

    print("\n4) Saving embedding...")
    out_df = pd.DataFrame(embedding, columns=["umap1", "umap2"])
    out_df["Region"] = regions_sub.values
    out_df["Spot"] = combined["Spot"].iloc[idx].reset_index(drop=True).values
    out_df.to_csv(outdir / "tables" / "umap_embedding.csv", index=False)

    plot_umap(embedding, regions_sub, outdir, args.n_neighbors, args.min_dist, len(idx))

    print(f"\n5) Embedding quality statistics (trustworthiness + silhouette, "
          f"on a subsample of {args.stats_sample_size} pixels)...")
    quality_summary, sil_by_region = embedding_quality_metrics(
        x_sub, embedding, regions_sub, args.n_neighbors, args.stats_sample_size, args.seed,
    )
    print(f"   trustworthiness = {quality_summary['trustworthiness']:.3f} (1.0 = projection "
          f"perfectly faithful to the original neighborhood)")
    print(f"   global silhouette = {quality_summary['silhouette_global']:.3f} "
          f"(close to +1 = regions are compact and well separated in UMAP space)")
    print(sil_by_region.to_string(index=False))
    pd.DataFrame([quality_summary]).to_csv(outdir / "tables" / "umap_quality_metrics.csv", index=False)
    sil_by_region.to_csv(outdir / "tables" / "umap_silhouette_by_region.csv", index=False)

    print(f"\n6) Region-separation test on UMAP1/UMAP2 ({args.n_clusters} "
          f"pseudo-replicates/region, test='{args.test}')...")
    sep_df = region_separation_test(
        embedding, regions_sub, region_order, args.n_clusters, args.pseudobulk_stat,
        args.test, args.alpha, args.seed,
    )
    sep_df.to_csv(outdir / "tables" / "umap_region_separation.csv", index=False)
    print(sep_df.to_string(index=False))

    print(f"\nDone. Embedding: {outdir / 'tables' / 'umap_embedding.csv'}")
    print(f"Figure: {outdir / 'figures' / 'umap_scatter.svg'}")
    print(f"Quality metrics: {outdir / 'tables' / 'umap_quality_metrics.csv'}")
    print(f"Region separation: {outdir / 'tables' / 'umap_region_separation.csv'}")


if __name__ == "__main__":
    main()
