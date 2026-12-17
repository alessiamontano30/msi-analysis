"""
Top characteristic analytes (m/z) for each region: which m/z have an average intensity much
higher there than in all the other regions combined, i.e. how specific they are to that
region, not just whether that region has the maximum value.

Uses the per-region average intensities in the SCiLS average file (the same source the
`analyze` command uses for 'region_highest_avg_intensity' in the loadings), not the per-pixel
matrices: much faster, as the averages precomputed by SCiLS are enough here.

Specificity metric: log2 fold change between the region's average intensity and the MEAN of
the other regions: log2fc = log2( (avg_region + pseudocount) / (mean(avg_others) +
pseudocount) ). A high value means the analyte is much more intense in that region than in
the others combined.

This gives the direction and magnitude of the specificity, not its significance: for the
per-analyte statistics see the `fdr` / `fdr-pseudobulk` commands.

Usage:
    msi-stats region-markers
    msi-stats region-markers --top-n 10
    msi-stats region-markers --config msi_config.json

Requires: pandas, numpy, matplotlib.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .analysis import (
    region_palette,
    load_average_file,
    load_run_config,
)

INK = "#0b0b0b"
MUTED = "#898781"


def _token_in_name(token: str, name: str) -> bool:
    """True if token appears in name as a whole name: 'IR_1' is in 'IR_1-Total Ion Count.csv'
    and in 'sample_IR_1-...', '28711' in 'reg seg 28711 tes tot-...', but 'IR_1' is NOT in 'IR_11-...'
    nor in 'IRP_1-...' (the name must not continue with, or follow, a letter or a digit)."""
    pattern = r"(?<![A-Za-z0-9])" + re.escape(token.strip()) + r"(?![A-Za-z0-9])"
    return re.search(pattern, name, flags=re.IGNORECASE) is not None


def map_avg_cols_to_labels(avg_cols: list[str], region_files: dict[str, str]) -> dict[str, str]:
    """The avg_<token> columns from the average file are derived from the SCiLS region names
    (e.g. 'avg_IR_6' from '... - IR_6 - Total Ion Count'); this maps them to the region labels
    of the configuration: a label equal to the token first (case ignored), then a region file
    whose name contains the token as a whole name. Each label is used once; a column that
    matches no label, or several, keeps its token as name and is reported."""
    mapping, used, problems = {}, set(), []
    for col in avg_cols:
        token = col.replace("avg_", "", 1).strip()
        exact = [lab for lab in region_files if lab.strip().lower() == token.lower() and lab not in used]
        in_name = [lab for lab, fname in region_files.items()
                   if lab not in used and _token_in_name(token, fname)]
        candidates = exact or in_name
        if len(candidates) == 1:
            mapping[col] = candidates[0]
            used.add(candidates[0])
        else:
            mapping[col] = token
            problems.append(f"'{token}' " + ("matches no region file" if not candidates
                                             else "matches several: " + ", ".join(candidates)))
    if problems:
        unmatched = [lab for lab in region_files if lab not in used]
        print("   WARNING: some region names of the average file could not be matched to the region "
              "files:\n     " + "\n     ".join(problems)
              + ("\n   Regions of the configuration left without an average column: " + ", ".join(unmatched)
                 if unmatched else ""))
    if region_files and not used:
        raise SystemExit(
            "None of the region names in the average file ("
            + ", ".join(c.replace("avg_", "", 1) for c in avg_cols)
            + ") matches the region files (" + ", ".join(region_files.values()) + "). The average "
            "file must come from the same SCiLS export as the region files, with the same region "
            "names; otherwise set the region labels in msi_config.json to the names used in the "
            "average file."
        )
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
        color = region_palette(len(region_order))[i]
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
        help="Configuration JSON (see msi_config.example.json). Without --config: msi_config.json in --basedir "
        "if present, otherwise the SCiLS exports in --basedir are recognized automatically.",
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
