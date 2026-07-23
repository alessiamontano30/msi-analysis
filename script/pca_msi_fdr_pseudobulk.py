"""
Like `pca_msi_fdr.py`, but testing regions on PSEUDO-REPLICATES instead of raw pixels.

Why this is needed: pixels within the same region are NOT independent observations — adjacent
pixels share the same local biology (spatial autocorrelation). Treating ~193,000 pixels as
193,000 independent replicates (as `pca_msi_fdr.py` does) is textbook pseudo-replication: it
artificially inflates the test's sample size, collapsing the p-value/q-value to 0 even for
biologically irrelevant differences (verified: ALL 45 q-values from `pca_msi_fdr.py` are
exactly 0.0 in double precision).

Standard solution in the omics/spatial literature ("pseudobulk" analysis): instead of the
single pixel, the statistical unit becomes a sub-cluster of similar pixels within the region —
here, the 50 mini-clusters per region already computed with MiniBatchKMeans in
`pca_heatmap_replicates.py` (same setting, updated from 40 to 50, already validated by the
commissioner as "N ROIs inside the general ROI"). For each of the 50 sub-clusters per region,
a single value is computed (median, as in the heatmaps, for consistency with the already
validated methodology) for each m/z: the per-analyte test (Kruskal-Wallis/ANOVA + FDR) then
compares the 4 regions on these ~200 aggregated values (50 per region), not on 193,000 pixels
— a much more honest sample size, with p/q-values that genuinely vary again instead of all
saturating to zero.

Usage:
    python3 pca_msi_fdr_pseudobulk.py
    python3 pca_msi_fdr_pseudobulk.py --n-clusters 50 --stat median
    python3 pca_msi_fdr_pseudobulk.py --test anova
    python3 pca_msi_fdr_pseudobulk.py --config msi_config.json

Requires: pandas, numpy, scikit-learn, scipy, statsmodels, matplotlib (in addition to
pca_msi_analysis.py and pca_msi_fdr.py in the same folder, whose functions it reuses without
modifying them).
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

from pca_msi_analysis import (
    build_pixel_dataset,
    preprocess,
    load_run_config,
)
from pca_msi_fdr import per_analyte_test, annotate_with_average, plot_fdr


def build_pseudobulk(
    scaled_df: pd.DataFrame, mz_cols: list[str], region_order: list[str], n_clusters: int, stat: str, seed: int = 0
) -> pd.DataFrame:
    agg_func = "median" if stat == "median" else "mean"
    rows = []
    for region in region_order:
        mask = (scaled_df["Region"] == region).to_numpy()
        x = scaled_df.loc[mask, mz_cols].to_numpy()

        k = max(2, min(n_clusters, mask.sum() // 50))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
            km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=10, batch_size=2048).fit(x)

        sub = pd.DataFrame(x, columns=mz_cols)
        sub["cluster"] = km.labels_
        pseudo = sub.groupby("cluster")[mz_cols].agg(agg_func).reset_index(drop=True)
        pseudo.insert(0, "Region", region)
        rows.append(pseudo)
        print(f"   {region}: {k} pseudo-replicates (median per sub-cluster, MiniBatchKMeans)")

    return pd.concat(rows, ignore_index=True)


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
    parser.add_argument("--n-clusters", type=int, default=50, help="Pseudo-replicates (sub-clusters) per region")
    parser.add_argument(
        "--stat", choices=["median", "mean"], default="median",
        help="Aggregation statistic per sub-cluster: 'median' (default, consistent with the heatmaps) or 'mean'",
    )
    parser.add_argument("--test", choices=["kruskal", "anova"], default="kruskal")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--top-n", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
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

    scaled_df = pd.DataFrame(x_scaled, columns=mz_cols)
    scaled_df["Region"] = combined["Region"].values

    print(f"\n2) Building pseudo-replicates ({args.n_clusters} sub-clusters/region, stat='{args.stat}')...")
    pseudobulk_df = build_pseudobulk(scaled_df, mz_cols, region_order, args.n_clusters, args.stat, args.seed)
    print(f"   Total pseudo-replicates: {len(pseudobulk_df)} (instead of {len(scaled_df)} raw pixels)")
    pseudobulk_df.to_csv(outdir / "tables" / "fdr_pseudobulk_units.csv", index=False)

    print(f"\n3) Per-analyte test between {pseudobulk_df['Region'].nunique()} regions "
          f"(test='{args.test}') on {len(mz_cols)} m/z, on the pseudo-replicates...")
    df = per_analyte_test(pseudobulk_df, mz_cols, args.test)

    print(f"\n4) FDR correction (Benjamini-Hochberg, alpha={args.alpha})...")
    df = annotate_with_average(df, avg_df)
    n_sig = int(df["significant"].sum())
    print(f"   {n_sig}/{len(df)} analytes significant at q < {args.alpha}")
    print(f"   q-value: min={df['q_value'].min():.3g}  max={df['q_value'].max():.3g}  "
          f"(in pca_msi_fdr.py, on raw pixels, they were all exactly 0.0)")

    out_path = outdir / "tables" / "fdr_pseudobulk_per_analyte.csv"
    df.to_csv(out_path, index=False)

    cols_to_print = ["mz", "statistic", "p_value", "q_value", "effect_size", "significant"]
    if "region_highest_avg_intensity" in df.columns:
        cols_to_print.append("region_highest_avg_intensity")
    print(f"\n--- Top {args.top_n} analytes by q-value (now informative, not all zero) ---")
    print(df.sort_values("q_value")[cols_to_print].head(args.top_n).to_string(index=False))

    print("\n5) Generating figure...")
    out_name = "fdr_pseudobulk_per_analyte.svg"
    plot_fdr(df, args.alpha, args.test, outdir, out_name=out_name)

    print(f"\nDone. Pseudo-replicates: {outdir / 'tables' / 'fdr_pseudobulk_units.csv'}")
    print(f"Table: {out_path}")
    print(f"Figure: {outdir / 'figures' / out_name}")


if __name__ == "__main__":
    main()
