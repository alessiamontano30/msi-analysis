"""
Per-analyte statistical test (for each of the 45 m/z) between regions, with multiple-testing
correction via False Discovery Rate (Benjamini-Hochberg) -> q-value.

Why this is needed, in addition to what's already done in pca_msi_analysis.py: the PCA
loadings identify the analytes that weigh most on region separation, but they are not a
hypothesis test — they don't give a p-value per analyte. Here instead each of the 45 m/z is
tested EXPLICITLY, separately, to see whether its (scaled) intensity differs between regions
(a k-group omnibus test). Doing this on 45 variables at once, however, inflates the risk of
false positives (multiple testing): with a single test at alpha=0.05, one would expect ~2-3
false positives out of 45 tests even if no analyte were truly different. FDR correction
(Benjamini-Hochberg, via statsmodels) converts the 45 p-values into q-values, which control
the expected proportion of false positives among the results declared significant — standard
in proteomics/metabolomics for "differential abundance" tables.

Default test: Kruskal-Wallis (non-parametric, rank-based), not ANOVA. Reason: in the
methodology already validated for this dataset (see project memory), skewness after
log2+auto-scaling remains high for several m/z (up to ~2.4) — the median is already preferred
over the mean for the same reason in the heatmaps. Kruskal-Wallis compares distributions via
ranks and is more robust to long tails/outlier pixels than an ANOVA on the raw (scaled)
values. --test anova remains available for those who prefer to stay consistent with the ANOVA
already used on the PCA scores in pca_msi_analysis.py.

Usage:
    python3 pca_msi_fdr.py                          # Kruskal-Wallis + FDR (default)
    python3 pca_msi_fdr.py --test anova
    python3 pca_msi_fdr.py --alpha 0.01
    python3 pca_msi_fdr.py --config msi_config.json  # on a different sample

Requires: pandas, numpy, scipy, statsmodels, matplotlib (in addition to pca_msi_analysis.py in
the same folder, whose functions it reuses without modifying it).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import multipletests

from pca_msi_analysis import (
    build_pixel_dataset,
    preprocess,
    load_run_config,
)

INK = "#0b0b0b"
MUTED = "#898781"
SIG_COLOR = "#e34948"
NONSIG_COLOR = "#c9c7c0"


def per_analyte_test(
    scaled_df: pd.DataFrame, mz_cols: list[str], test: str
) -> pd.DataFrame:
    region_labels = scaled_df["Region"].unique().tolist()
    k = len(region_labels)
    n_total = len(scaled_df)

    rows = []
    for mz in mz_cols:
        groups = [scaled_df.loc[scaled_df["Region"] == r, mz].to_numpy() for r in region_labels]

        if test == "kruskal":
            stat, p_val = stats.kruskal(*groups)
            # eta-squared (H), effect size analogous to the one already used for the ANOVA
            # on PCA scores (Tomczak & Tomczak 2014): (H - k + 1) / (n - k)
            effect = (stat - k + 1) / (n_total - k)
        else:
            stat, p_val = stats.f_oneway(*groups)
            grand_mean = scaled_df[mz].mean()
            ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
            ss_total = ((scaled_df[mz] - grand_mean) ** 2).sum()
            effect = ss_between / ss_total if ss_total > 0 else np.nan

        rows.append({"mz": float(mz), "statistic": stat, "p_value": p_val, "effect_size": effect})

    df = pd.DataFrame(rows)
    reject, q_values, _, _ = multipletests(df["p_value"].to_numpy(), method="fdr_bh")
    df["q_value"] = q_values
    df["significant"] = reject
    return df.sort_values("q_value").reset_index(drop=True)


def annotate_with_average(df: pd.DataFrame, avg_df: pd.DataFrame) -> pd.DataFrame:
    avg_indexed = avg_df.set_index("mz")
    avg_cols = [c for c in avg_indexed.columns if c.startswith("avg_")]
    if not avg_cols:
        return df
    avg_mz_array = avg_indexed.index.to_numpy(dtype=float)

    def nearest_avg_row(mz):
        idx = np.abs(avg_mz_array - mz).argmin()
        return avg_indexed.iloc[idx]

    extra = df["mz"].apply(nearest_avg_row)
    df = pd.concat([df.reset_index(drop=True), extra.reset_index(drop=True)], axis=1)
    df["region_highest_avg_intensity"] = df[avg_cols].idxmax(axis=1).str.replace("avg_", "", regex=False)
    return df


def plot_fdr(df: pd.DataFrame, alpha: float, test: str, outdir: Path, out_name: str = "fdr_per_analyte.svg"):
    # With a very large N of pixels, the q-value (like the p-value) tends to saturate to ~0
    # for almost every analyte even for modest differences between regions (the same
    # phenomenon already documented for the ANOVA on PCA scores) — a plot ordered by
    # -log10(q) thus becomes a wall of identical bars, with no discriminative power. It is
    # instead ordered by effect_size, which stays informative regardless of N.
    ordered = df.sort_values("effect_size", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7, max(4, 0.22 * len(ordered) + 1.5)))

    colors = [SIG_COLOR if s else NONSIG_COLOR for s in ordered["significant"]]
    y_pos = range(len(ordered))
    ax.barh(y_pos, ordered["effect_size"], color=colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{mz:.3f}" for mz in ordered["mz"]], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel(
        "effect size (eta²-H, Kruskal-Wallis)" if test == "kruskal" else "effect size (eta², ANOVA)",
        color=INK,
    )
    ax.set_ylabel("m/z", color=INK)
    ax.set_title(
        f"Per-analyte test between regions ({test}) + FDR (Benjamini-Hochberg)\n"
        f"{ordered['significant'].sum()}/{len(ordered)} significant at q<{alpha} — ordered by effect size"
    )
    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=SIG_COLOR, label=f"significant (q<{alpha})"),
            plt.Rectangle((0, 0), 1, 1, color=NONSIG_COLOR, label=f"not significant (q≥{alpha})"),
        ],
        fontsize=8,
    )
    ax.tick_params(colors=MUTED)
    fig.tight_layout()
    fig.savefig(outdir / "figures" / out_name, dpi=200, bbox_inches="tight")
    plt.close(fig)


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
    parser.add_argument("--test", choices=["kruskal", "anova"], default="kruskal")
    parser.add_argument("--alpha", type=float, default=0.05, help="Threshold on the q-value to call an analyte significant")
    parser.add_argument("--top-n", type=int, default=15, help="How many rows to print to screen")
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

    scaled_df = pd.DataFrame(x_scaled, columns=mz_cols)
    scaled_df["Region"] = combined["Region"].values

    print(f"\n2) Per-analyte test between {scaled_df['Region'].nunique()} regions "
          f"(test='{args.test}') on {len(mz_cols)} m/z...")
    df = per_analyte_test(scaled_df, mz_cols, args.test)

    print(f"\n3) FDR correction (Benjamini-Hochberg, alpha={args.alpha})...")
    df = annotate_with_average(df, avg_df)
    n_sig = int(df["significant"].sum())
    print(f"   {n_sig}/{len(df)} analytes significant at q < {args.alpha}")

    out_path = outdir / "tables" / "fdr_per_analyte.csv"
    df.to_csv(out_path, index=False)

    cols_to_print = ["mz", "statistic", "p_value", "q_value", "effect_size", "significant"]
    if "region_highest_avg_intensity" in df.columns:
        cols_to_print.append("region_highest_avg_intensity")
    top_by_effect = df.sort_values("effect_size", ascending=False)
    print(f"\n--- Top {args.top_n} analytes by effect size ---")
    print(top_by_effect[cols_to_print].head(args.top_n).to_string(index=False))
    print(
        "\nNote: with a very large number of pixels, the q-value tends to saturate to ~0 for "
        "almost every analyte even for modest differences between regions (the same effect "
        "already seen for the ANOVA on PCA scores) — the CSV table stays ordered by q-value "
        "(standard FDR convention), but for practical relevance use effect_size, not the "
        "q-value itself."
    )

    print("\n4) Generating figure...")
    plot_fdr(df, args.alpha, args.test, outdir)

    print(f"\nDone. Table: {out_path}")
    print(f"Figure: {outdir / 'figures' / 'fdr_per_analyte.svg'}")


if __name__ == "__main__":
    main()
