"""
ROC curves + AUC for the characterizing analytes already selected by the
`characterizing-analytes` command (in any of its modes: threshold, stepwise, or
top-N-per-region) — for each analyte, how well its (scaled, log2+auto-scaling) intensity
discriminates the region that best characterizes it ("best_region") from the rest
("one-vs-rest"), pixel by pixel.

Why in addition to log2FC and eta^2-H (already computed upstream): log2FC and eta^2 measure
the magnitude of the difference between the medians/means of the distributions, but don't
directly say how well a single intensity value would let you classify a pixel as belonging or
not to that region — that is, how much the two distributions (region vs the rest) overlap.
AUC=1.0 means perfect separation (no overlap), AUC=0.5 means no discriminative power (the two
distributions are indistinguishable based on this analyte alone). Same logic as ROC curves for
a single marker in clinical diagnostics (e.g. Scanpy/scikit-learn for gene markers).

Unlike the significance test (the `fdr-pseudobulk` command), this uses RAW PIXELS, not
pseudo-replicates: AUC is a descriptive measure of separability, not a hypothesis test, so the
pseudo-replication problem (which artificially inflates a test's significance) doesn't apply
the same way — if anything, the practical question ("how well would I classify ONE pixel by
looking at this m/z") is precisely about individual pixels.

Usage:
    msi-stats characterizing-analytes-roc
    msi-stats characterizing-analytes-roc --analytes-table pca_output/tables/characterizing_analytes_threshold.csv
    msi-stats characterizing-analytes-roc --config msi_config.json

Requires: pandas, numpy, scikit-learn, matplotlib. Must be run AFTER the
`characterizing-analytes` command (reads its output CSV, does not recompute it).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

from .analysis import (
    read_labelled_table,
    region_palette,
    build_pixel_dataset,
    preprocess,
    load_run_config,
    resolve_input_table,
)

INK = "#0b0b0b"
MUTED = "#898781"


def compute_roc_curves(
    x_scaled: np.ndarray, mz_cols: list[str], regions: pd.Series, selected_df: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """For each selected analyte, one-vs-rest ROC (best_region vs the rest) on the raw
    pixels. Returns (summary table with AUC, dict {(mz, best_region): (fpr, tpr)})."""
    rows = []
    curves = {}
    for row in selected_df.itertuples():
        mz_key = f"{row.mz:.3f}"
        col_idx = mz_cols.index(mz_key)
        scores = x_scaled[:, col_idx]
        labels = (regions.values == row.best_region).astype(int)

        fpr, tpr, _ = roc_curve(labels, scores)
        auc = roc_auc_score(labels, scores)

        rows.append({
            "mz": row.mz, "best_region": row.best_region, "auc": auc,
            "n_pos": int(labels.sum()), "n_neg": int((1 - labels).sum()),
        })
        curves[(mz_key, row.best_region)] = (fpr, tpr)

    summary = pd.DataFrame(rows).sort_values("auc", ascending=False).reset_index(drop=True)
    return summary, curves


def plot_roc_by_region(
    summary: pd.DataFrame, curves: dict, region_order: list[str], outdir: Path,
    title: str = "One-vs-rest ROC for each characterizing analyte (best_region vs the rest, raw pixels)",
):
    regions_present = [r for r in region_order if r in summary["best_region"].unique()]
    n = len(regions_present)
    n_cols = min(n, 3)
    n_rows = math.ceil(n / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 4.0 * n_rows), squeeze=False)
    axes_flat = axes.flatten()

    for i, region in enumerate(regions_present):
        ax = axes_flat[i]
        color = region_palette(len(region_order))[region_order.index(region)]
        sub = summary[summary["best_region"] == region].sort_values("auc", ascending=False)

        for j, row in enumerate(sub.itertuples()):
            fpr, tpr = curves[(f"{row.mz:.3f}", region)]
            alpha = 0.9 - 0.5 * (j / max(len(sub) - 1, 1))
            ax.plot(fpr, tpr, color=color, alpha=alpha, linewidth=1.3,
                     label=f"{row.mz:.3f} (AUC={row.auc:.2f})")

        ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=0.8)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("False positive rate", color=INK, fontsize=8)
        ax.set_ylabel("True positive rate", color=INK, fontsize=8)
        ax.set_title(f"{region} (n={len(sub)} analytes)", color=INK, fontsize=9)
        ax.tick_params(colors=MUTED, labelsize=7)
        ax.legend(fontsize=6, loc="lower right", frameon=False)

    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.suptitle(title, color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "characterizing_analytes_roc.svg", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--basedir", type=str, default=".")
    parser.add_argument("--outdir", type=str, default="pca_output")
    parser.add_argument(
        "--config", type=str, default=None,
        help="Configuration JSON (see msi_config.example.json), only to derive the region order and "
        "rebuild the pixel x m/z matrix; the list of selected analytes is still the one already "
        "computed by the `characterizing-analytes` command.",
    )
    parser.add_argument(
        "--analytes-table", type=str, default=None,
        help="CSV produced by the `characterizing-analytes` command (any mode: threshold, "
        "stepwise, or top-N-per-region — only the 'mz' and 'best_region' columns are needed). "
        "Default: <outdir>/tables/characterizing_analytes_stepwise.csv; a relative path is "
        "resolved against --basedir.",
    )
    args = parser.parse_args()

    base_dir = Path(args.basedir).resolve()
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = base_dir / outdir
    (outdir / "figures").mkdir(parents=True, exist_ok=True)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)

    cfg = load_run_config(args.config, base_dir)
    region_order = list(cfg["region_files"].keys())

    analytes_path = resolve_input_table(
        args.analytes_table, "characterizing_analytes_stepwise.csv", base_dir, outdir
    )
    print(f"1) Reading {analytes_path.name} (already-selected characterizing analytes)...")
    selected_df = read_labelled_table(analytes_path, ["best_region"])
    print(f"   {len(selected_df)} analytes read")
    if selected_df.empty:
        print("\nNo characterizing analytes were selected, so there is nothing to compute ROC curves on.\n"
              "This is a result, not an error: see characterizing_analytes_*_not_selected.csv for why "
              "each analyte was excluded.")
        return

    print("\n2) Rebuilding the pixel x m/z matrix and normalizing (log2 + auto-scaling)...")
    combined, _ = build_pixel_dataset(
        cfg["region_files"], cfg["average_file"], base_dir,
        gap_da=cfg["mz_gap_da"], match_tol_da=cfg["mz_match_tol_da"],
    )
    mz_cols = [c for c in combined.columns if c not in ("Region", "Spot")]
    x_scaled, _, _ = preprocess(combined, mz_cols, pseudocount=cfg["pseudocount"])

    print(f"\n3) Computing one-vs-rest ROC/AUC for {len(selected_df)} analytes, on {len(combined)} raw pixels...")
    summary, curves = compute_roc_curves(x_scaled, mz_cols, combined["Region"], selected_df)

    out_path = outdir / "tables" / "characterizing_analytes_roc_auc.csv"
    summary.to_csv(out_path, index=False)

    print("\n--- AUC per region (ordered by decreasing AUC) ---")
    for region in region_order:
        sub = summary[summary["best_region"] == region]
        if sub.empty:
            continue
        print(f"\n{region} (n={len(sub)}, mean AUC={sub['auc'].mean():.3f}):")
        print(sub[["mz", "auc", "n_pos", "n_neg"]].to_string(index=False))

    print("\n4) Generating ROC figure...")
    plot_roc_by_region(summary, curves, region_order, outdir)

    print(f"\nDone. Table: {out_path}")
    print(f"Figure: {outdir / 'figures' / 'characterizing_analytes_roc.svg'}")


if __name__ == "__main__":
    main()
