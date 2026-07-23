"""
Top characteristic analytes (m/z) for each region: for each region, which m/z have an average
intensity much higher there than in all the other regions combined — not just "the maximum
among the values", but how specific they are to that region.

Uses the per-region average intensities already present in the average file (reg seg
tutte_average.csv, the same source pca_msi_analysis.py uses for 'region_highest_avg_intensity'
in the loadings), not the raw pixel x m/z matrices: much faster, no need to re-read the huge
per-region CSVs, since the average already precomputed by SCiLS is enough here.

Specificity metric: log2 fold change between the region's average intensity and the MEAN of
the other regions: log2fc = log2( (avg_region + pseudocount) / (mean(avg_others) +
pseudocount) ). A high value means the analyte is much more intense in that region than in the
others combined — different (and stricter) from simply "it's the maximum among the values",
which can happen even with minimal differences between regions.

For the statistical rigor (p/q-value, effect size) of a single m/z, cross-reference with
pca_output/tables/fdr_per_analyte.csv (pca_msi_fdr.py) — here only the direction and magnitude
of the per-region specificity are examined, not significance.

Usage:
    python3 pca_msi_region_markers.py
    python3 pca_msi_region_markers.py --top-n 10
    python3 pca_msi_region_markers.py --config msi_config.json

Requires: pandas, numpy, matplotlib (in addition to pca_msi_analysis.py in the same folder).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pca_msi_analysis import (
    REGION_PALETTE,
    load_average_file,
    load_run_config,
)

INK = "#0b0b0b"
MUTED = "#898781"


def map_avg_cols_to_labels(avg_cols: list[str], region_files: dict[str, str]) -> dict[str, str]:
    """The avg_<token> columns from the average file are derived from the SCiLS file name
    (e.g. 'avg_64191' from 'reg seg 64191 tes tot...csv'); this reconstructs the mapping to
    the region labels used everywhere in the project (e.g. 'R4_64191'), by looking for the
    token inside the file name."""
    mapping = {}
    for col in avg_cols:
        token = col.replace("avg_", "")
        for label, fname in region_files.items():
            if token in fname:
                mapping[col] = label
                break
        else:
            mapping[col] = token
    return mapping


def compute_region_markers(
    avg_df: pd.DataFrame, region_files: dict[str, str], pseudocount: float
) -> pd.DataFrame:
    avg_cols = [c for c in avg_df.columns if c.startswith("avg_")]
    col_to_label = map_avg_cols_to_labels(avg_cols, region_files)

    rows = []
    for col in avg_cols:
        label = col_to_label[col]
        other_cols = [c for c in avg_cols if c != col]
        other_mean = avg_df[other_cols].mean(axis=1)
        log2fc = np.log2((avg_df[col] + pseudocount) / (other_mean + pseudocount))
        rows.append(
            pd.DataFrame(
                {
                    "region": label,
                    "mz": avg_df["mz"],
                    "avg_intensity_region": avg_df[col],
                    "avg_intensity_other_regions": other_mean,
                    "log2fc": log2fc,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def plot_region_markers(df: pd.DataFrame, region_order: list[str], top_n: int, outdir: Path):
    n_regions = len(region_order)
    n_cols = 2
    n_rows = int(np.ceil(n_regions / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(11, 3.2 * n_rows), squeeze=False)

    for i, region in enumerate(region_order):
        ax = axes[i // n_cols][i % n_cols]
        top = df[df["region"] == region].sort_values("log2fc", ascending=False).head(top_n)
        top = top.sort_values("log2fc")  # ascending order so barh reads bottom-to-top
        color = REGION_PALETTE[i % len(REGION_PALETTE)]
        ax.barh([f"{mz:.3f}" for mz in top["mz"]], top["log2fc"], color=color)
        ax.set_title(region, color=INK, fontsize=10)
        ax.set_xlabel("log2 fold change vs other regions", color=INK, fontsize=8)
        ax.tick_params(labelsize=7, colors=MUTED)
        ax.axvline(0, color=INK, linewidth=0.5)

    for j in range(n_regions, n_rows * n_cols):
        axes[j // n_cols][j % n_cols].axis("off")

    fig.suptitle(f"Top {top_n} characteristic analytes (m/z) per region", color=INK, y=1.0)
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "region_markers.svg", dpi=200, bbox_inches="tight")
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
    parser.add_argument("--top-n", type=int, default=10, help="How many m/z per region to show")
    args = parser.parse_args()

    base_dir = Path(args.basedir).resolve()
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = base_dir / outdir
    (outdir / "figures").mkdir(parents=True, exist_ok=True)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)

    cfg = load_run_config(args.config, base_dir)
    region_order = list(cfg["region_files"].keys())

    print("1) Reading the average file (per-region average intensities, already computed by SCiLS)...")
    avg_df = load_average_file(base_dir / cfg["average_file"])

    print("\n2) Computing log2 fold change per region (region vs mean of the others)...")
    df = compute_region_markers(avg_df, cfg["region_files"], cfg["pseudocount"])
    out_path = outdir / "tables" / "region_markers.csv"
    df.sort_values(["region", "log2fc"], ascending=[True, False]).to_csv(out_path, index=False)

    for region in region_order:
        top = df[df["region"] == region].sort_values("log2fc", ascending=False).head(args.top_n)
        print(f"\n--- Top {args.top_n} m/z for {region} ---")
        print(top[["mz", "avg_intensity_region", "avg_intensity_other_regions", "log2fc"]].to_string(index=False))

    print("\n3) Generating figure...")
    plot_region_markers(df, region_order, args.top_n, outdir)

    print(f"\nDone. Table: {out_path}")
    print(f"Figure: {outdir / 'figures' / 'region_markers.svg'}")


if __name__ == "__main__":
    main()
