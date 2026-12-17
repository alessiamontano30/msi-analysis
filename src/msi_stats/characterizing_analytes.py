"""
Final selection of characterizing analytes (m/z), combining a STATISTICAL and a BIOLOGICAL
criterion, and visualization as a "dot plot" (x = selected analytes, y = the regions) to see
at a glance how each characterizing analyte behaves across all regions, not just in the one
that makes it significant.

Selection criteria (both required, not alternatives):
  - STATISTICAL: q-value < alpha (default 0.05) from the per-analyte test ON PSEUDO-REPLICATES
    (the `fdr-pseudobulk` command — honest sample size, not the pseudo-replicated raw pixels of
    the `fdr` command, whose q-values are all saturated at 0 and therefore useless as a filter).
  - BIOLOGICAL (magnitude of the effect, not just its significance):
      |log2 fold change| > log2fc_threshold (default 1, i.e. at least a doubling/halving
      relative to the mean of the other regions — from the `region-markers` command) IN AT
      LEAST ONE region, OR eta^2-H > eta2_threshold (default 0.14, the conventional Cohen
      threshold for a "large effect", extended to eta^2 — from the `fdr-pseudobulk` command).

This script does NOT recompute the tests from scratch: it reads the tables already produced by
the `fdr-pseudobulk` and `region-markers` commands (same pattern already used elsewhere in the
project, e.g. the `heatmap` command reading pca_loadings_top.csv). Those two commands must
therefore be rerun BEFORE this one, so the tables are fresh (in particular after changing
--n-clusters).

Dot plot: dot color = that analyte's log2FC in that region (blue = below the mean of the
other regions, red = above); dot size = the analyte's eta^2-H (how much the region as a whole
explains that analyte's variance — the same across all rows of a column, since it's a
property of the analyte, not of the single region). The analytes on the x-axis are grouped by
the region that best characterizes them (highest log2FC), and ordered by decreasing log2FC
within each group.

STEPWISE mode (--stepwise): on some samples, all (or nearly all) analytes already pass the
statistical criterion (q<alpha for every one) — in that case, the biological criterion alone
decides who enters the dot plot, and some analytes are excluded by a thin margin (e.g. log2FC
0.87 against a threshold of 1.0). Instead of manually choosing more permissive thresholds for
everyone, --stepwise keeps log2fc-threshold/eta2-threshold as the INITIAL threshold (the
strictest, tier 0) and, for each analyte that doesn't clear it, lowers it in steps
(--log2fc-step, --eta2-step) up to a maximum of --n-steps times, without going below a minimum
floor (--min-log2fc-threshold, --min-eta2-threshold) beyond which the analyte stays excluded
and is flagged as such. Each selected analyte carries the tier/threshold that let it in
(columns 'step', 'log2fc_threshold_used', 'eta2_threshold_used' in the CSV), and the dot plot
annotates the tier next to each m/z on the x-axis, with a caption listing what each tier
actually used corresponds to.

Usage:
    msi-stats characterizing-analytes
    msi-stats characterizing-analytes --alpha 0.05 --log2fc-threshold 1 --eta2-threshold 0.14
    msi-stats characterizing-analytes --stepwise --n-steps 2 --log2fc-step 0.2 --eta2-step 0.02
    msi-stats characterizing-analytes --config msi_config.json

Requires: pandas, numpy, matplotlib. Does not modify or recompute the `fdr-pseudobulk` /
`region-markers` commands' output: it must be rerun after them.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable

from .analysis import load_run_config, read_labelled_table, resolve_input_table

INK = "#0b0b0b"
MUTED = "#898781"


def build_merged_table(fdr_df: pd.DataFrame, markers_df: pd.DataFrame, region_order: list[str]) -> pd.DataFrame:
    pivot = markers_df.pivot(index="mz", columns="region", values="log2fc").reset_index()
    merged = fdr_df[["mz", "q_value", "effect_size"]].merge(pivot, on="mz", how="inner")

    region_cols = [r for r in region_order if r in merged.columns]
    if not region_cols:
        raise SystemExit(
            "None of the configured regions (" + ", ".join(region_order) + ") appears in the "
            "region-markers table (regions found: " + ", ".join(map(str, pivot.columns[1:])) + "). "
            "Rerun region-markers with the same configuration."
        )
    merged["max_abs_log2fc"] = merged[region_cols].abs().max(axis=1)
    merged["best_region"] = merged[region_cols].idxmax(axis=1)
    merged["best_region_log2fc"] = merged[region_cols].max(axis=1)
    return merged


def _order_by_region(selected: pd.DataFrame, region_order: list[str]) -> pd.DataFrame:
    selected = selected.copy()
    selected["best_region"] = pd.Categorical(selected["best_region"], categories=region_order, ordered=True)
    selected = selected.sort_values(["best_region", "best_region_log2fc"], ascending=[True, False])
    return selected.reset_index(drop=True)


def select_by_threshold(
    merged: pd.DataFrame, region_order: list[str], alpha: float, log2fc_threshold: float, eta2_threshold: float
) -> pd.DataFrame:
    passes_stat = merged["q_value"] < alpha
    passes_bio = (merged["max_abs_log2fc"] > log2fc_threshold) | (merged["effect_size"] > eta2_threshold)
    return _order_by_region(merged[passes_stat & passes_bio], region_order)


def select_stepwise(
    merged: pd.DataFrame,
    region_order: list[str],
    alpha: float,
    log2fc_threshold: float,
    eta2_threshold: float,
    log2fc_step: float,
    eta2_step: float,
    n_steps: int,
    min_log2fc_threshold: float,
    min_eta2_threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Like select_by_threshold, but if a statistically significant analyte (q<alpha) doesn't
    clear the tier-0 biological threshold (log2fc_threshold/eta2_threshold, the same defaults
    as select_by_threshold), the threshold is lowered in steps (by log2fc_step/eta2_step each
    time, up to n_steps times) until the analyte clears it, without going below
    min_log2fc_threshold/min_eta2_threshold. Returns (selected, excluded) — the excluded ones
    are the analytes that remain below threshold even at the most permissive tier allowed."""
    candidates = merged[merged["q_value"] < alpha].copy()

    steps, log2fc_used, eta2_used, ok = [], [], [], []
    for _, row in candidates.iterrows():
        found = False
        for k in range(n_steps + 1):
            lf_th = round(max(log2fc_threshold - k * log2fc_step, min_log2fc_threshold), 6)
            eta_th = round(max(eta2_threshold - k * eta2_step, min_eta2_threshold), 6)
            if row["max_abs_log2fc"] > lf_th or row["effect_size"] > eta_th:
                steps.append(k)
                log2fc_used.append(lf_th)
                eta2_used.append(eta_th)
                ok.append(True)
                found = True
                break
            if lf_th <= min_log2fc_threshold and eta_th <= min_eta2_threshold:
                break
        if not found:
            steps.append(np.nan)
            log2fc_used.append(np.nan)
            eta2_used.append(np.nan)
            ok.append(False)

    candidates["step"] = steps
    candidates["log2fc_threshold_used"] = log2fc_used
    candidates["eta2_threshold_used"] = eta2_used
    # dtype=bool guards against the case where `ok` is empty (no candidate passed q<alpha):
    # np.array([]) defaults to float64, and indexing a DataFrame with a float array is
    # interpreted by pandas as column selection, not row masking, silently dropping every
    # column (including 'best_region') instead of returning a same-columns, zero-row frame.
    ok = np.array(ok, dtype=bool)

    selected = _order_by_region(candidates[ok], region_order)
    excluded = candidates[~ok].drop(columns=["step", "log2fc_threshold_used", "eta2_threshold_used"])
    return selected, excluded


def select_top_n_per_region(merged: pd.DataFrame, region_order: list[str], alpha: float, top_n: int) -> pd.DataFrame:
    """For each region, the top_n m/z for which it is the 'best_region' (highest log2FC there
    among all regions), ordered by ascending q-value (most significant first) — does not
    require a magnitude threshold (log2FC/eta2), only that they be statistically significant
    (q < alpha)."""
    candidates = merged[merged["q_value"] < alpha]
    chunks = [
        candidates[candidates["best_region"] == region]
        .sort_values(["q_value", "effect_size"], ascending=[True, False])
        .head(top_n)
        for region in region_order
    ]
    selected = pd.concat(chunks, ignore_index=True) if chunks else candidates.iloc[0:0]
    return _order_by_region(selected, region_order)


def build_not_selected_table(
    fdr_df: pd.DataFrame, merged: pd.DataFrame, selected: pd.DataFrame, alpha: float, below_reason: str
) -> pd.DataFrame:
    """Every m/z of the FDR table that did not end up in `selected`, with the reason why:
    missing from the region-markers table, not significant (q >= alpha), or significant but
    discarded by the selection criterion (`below_reason`)."""
    not_selected = fdr_df[["mz", "q_value", "effect_size"]].drop_duplicates("mz")
    not_selected = not_selected[~not_selected["mz"].isin(selected["mz"])]
    not_selected = not_selected.merge(
        merged[["mz", "max_abs_log2fc", "best_region", "best_region_log2fc"]], on="mz", how="left"
    )
    not_selected["reason"] = np.where(
        ~not_selected["mz"].isin(merged["mz"]),
        "missing from region-markers table",
        np.where(not_selected["q_value"] >= alpha, f"not significant (q >= {alpha})", below_reason),
    )
    return not_selected.sort_values(["reason", "mz"]).reset_index(drop=True)


def plot_dotplot(
    selected: pd.DataFrame,
    region_order: list[str],
    outdir: Path,
    out_name: str = "characterizing_analytes_dotplot.svg",
    tier_legend_text: str | None = None,
    title: str = "Characterizing analytes per region\n"
                 "color = log2FC vs other regions, size = eta²-H (overall effect of the analyte)",
    axis_name: str = "Region",
    size_label: str = "eta²-H",
):
    has_tiers = "step" in selected.columns and selected["step"].notna().any()
    mz_keys = [f"{mz:.3f}" for mz in selected["mz"]]
    if has_tiers:
        tick_labels = [f"{key} (T{int(step)})" for key, step in zip(mz_keys, selected["step"])]
    else:
        tick_labels = mz_keys
    n_mz = len(mz_keys)
    n_regions = len(region_order)

    x_idx = {mz: i for i, mz in enumerate(mz_keys)}
    y_idx = {r: i for i, r in enumerate(region_order)}

    xs, ys, colors, sizes = [], [], [], []
    for _, row in selected.iterrows():
        mz_label = f"{row['mz']:.3f}"
        for region in region_order:
            xs.append(x_idx[mz_label])
            ys.append(y_idx[region])
            colors.append(row[region])
            sizes.append(row["effect_size"])

    sizes = np.array(sizes)
    size_scaled = 40 + 360 * (sizes - sizes.min()) / max(sizes.max() - sizes.min(), 1e-9)
    vmax = max(abs(min(colors)), abs(max(colors)), 1e-9)

    fig_w = max(8, 0.42 * n_mz + 2.5)
    fig, ax = plt.subplots(figsize=(fig_w, 1.0 * n_regions + 2.0))

    sc = ax.scatter(
        xs, ys, c=colors, s=size_scaled, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
        edgecolors=INK, linewidths=0.4,
    )

    ax.set_xticks(range(n_mz))
    ax.set_xticklabels(tick_labels, rotation=90, fontsize=8)
    ax.set_yticks(range(n_regions))
    ax.set_yticklabels(region_order, fontsize=9)
    ax.set_xlim(-0.5, n_mz - 0.5)
    ax.set_ylim(-0.5, n_regions - 0.5)
    ax.invert_yaxis()
    # Kept deliberately short: a longer label here gets clipped by bbox_inches="tight" on
    # save, since matplotlib centers the xlabel under the axes and does not always expand
    # the tight-cropped canvas to fit a wide, axes-centered Text artist (reproduced in
    # isolation independently of this plot). The full tier explanation lives in the
    # tier_legend_text caption below the figure instead, which does not have this issue.
    ax.set_xlabel(
        f"m/z (grouped by {axis_name.lower()}" + (", T# = tier" if has_tiers else "") + ")",
        color=INK,
    )
    ax.set_ylabel(axis_name, color=INK)
    ax.tick_params(colors=MUTED)
    ax.set_title(title, color=INK)

    cbar = fig.colorbar(ScalarMappable(norm=sc.norm, cmap="RdBu_r"), ax=ax, pad=0.02, fraction=0.04)
    cbar.set_label("log2FC", color=INK, fontsize=8)
    cbar.ax.tick_params(labelsize=7, colors=MUTED)

    legend_fontsize = 8
    legend_vals = np.linspace(sizes.min(), sizes.max(), 3)
    legend_sizes = 40 + 360 * (legend_vals - sizes.min()) / max(sizes.max() - sizes.min(), 1e-9)
    handles = [
        plt.scatter([], [], s=s, color=MUTED, edgecolors=INK, linewidths=0.4, label=f"{v:.2f}")
        for s, v in zip(legend_sizes, legend_vals)
    ]
    # matplotlib does not automatically widen the spacing between legend entries based on the
    # actual marker size: with large dots they overlap unless 'labelspacing' is forced to be
    # proportional to the largest dot's diameter (in fontsize units).
    max_diam_pt = 2 * np.sqrt(legend_sizes.max() / np.pi)
    labelspacing = max(1.5, max_diam_pt / legend_fontsize + 0.8)
    ax.legend(
        handles=handles, title=size_label, loc="upper left", bbox_to_anchor=(1.12, 1.0),
        frameon=False, fontsize=legend_fontsize, title_fontsize=legend_fontsize,
        labelspacing=labelspacing, handletextpad=1.2, borderaxespad=1.0,
    )

    fig.tight_layout()
    if tier_legend_text:
        fig.text(0.02, -0.02, tier_legend_text, fontsize=7, color=MUTED, ha="left", va="top", wrap=True)
    fig.savefig(outdir / "figures" / out_name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--basedir", type=str, default=".")
    parser.add_argument("--outdir", type=str, default="pca_output")
    parser.add_argument(
        "--config", type=str, default=None,
        help="Configuration JSON (see msi_config.example.json), only to derive the region order; "
        "the input tables are still the ones already computed by the 'fdr-pseudobulk' and "
        "'region-markers' commands.",
    )
    parser.add_argument("--fdr-table", type=str, default=None,
                        help="Default: <outdir>/tables/fdr_pseudobulk_per_analyte.csv, written by `fdr-pseudobulk`.")
    parser.add_argument("--markers-table", type=str, default=None,
                        help="Default: <outdir>/tables/region_markers.csv, written by `region-markers`.")
    parser.add_argument("--alpha", type=float, default=0.05, help="Threshold on the q-value (statistical criterion)")
    parser.add_argument("--log2fc-threshold", type=float, default=1.0, help="Threshold on |log2FC| (biological criterion)")
    parser.add_argument("--eta2-threshold", type=float, default=0.14, help="Threshold on eta²-H (biological criterion, large effect)")
    parser.add_argument(
        "--top-n-per-region", type=int, default=None,
        help="If set (e.g. 10), ignores the log2FC/eta2 thresholds and instead selects the top-N m/z "
        "by q-value (most significant first) among those with q<alpha and 'best_region' equal to "
        "each region. Default: None = use the log2FC/eta2 threshold criterion.",
    )
    parser.add_argument(
        "--stepwise", action="store_true",
        help="Instead of a single fixed biological threshold, starts from "
        "--log2fc-threshold/--eta2-threshold (tier 0) and, for each statistically significant "
        "analyte that doesn't clear it, lowers it in steps (--log2fc-step/--eta2-step) up to "
        "--n-steps times, without going below --min-log2fc-threshold/--min-eta2-threshold. "
        "Useful when (almost) all analytes are already statistically significant and the fixed "
        "biological threshold cuts out markers just below it. Incompatible with --top-n-per-region.",
    )
    parser.add_argument("--n-steps", type=int, default=2, help="[--stepwise] Maximum number of relaxation steps")
    parser.add_argument("--log2fc-step", type=float, default=0.2, help="[--stepwise] log2fc-threshold reduction per step")
    parser.add_argument("--eta2-step", type=float, default=0.02, help="[--stepwise] eta2-threshold reduction per step")
    parser.add_argument("--min-log2fc-threshold", type=float, default=0.1, help="[--stepwise] Minimum floor for log2fc-threshold")
    parser.add_argument("--min-eta2-threshold", type=float, default=0.02, help="[--stepwise] Minimum floor for eta2-threshold")
    args = parser.parse_args()

    if args.stepwise and args.top_n_per_region is not None:
        parser.error("--stepwise and --top-n-per-region are incompatible: choose one.")

    base_dir = Path(args.basedir).resolve()
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = base_dir / outdir
    (outdir / "figures").mkdir(parents=True, exist_ok=True)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)

    cfg = load_run_config(args.config, base_dir)
    region_order = list(cfg["region_files"].keys())

    fdr_path = resolve_input_table(args.fdr_table, "fdr_pseudobulk_per_analyte.csv", base_dir, outdir)
    markers_path = resolve_input_table(args.markers_table, "region_markers.csv", base_dir, outdir)

    print(f"1) Reading {fdr_path.name} (statistical test + FDR on the pseudo-replicates)...")
    fdr_df = pd.read_csv(fdr_path)
    print(f"   Reading {markers_path.name} (log2FC per region vs the others)...")
    markers_df = read_labelled_table(markers_path, ["region"])

    merged = build_merged_table(fdr_df, markers_df, region_order)

    tier_legend_text = None
    excluded = None
    if args.stepwise:
        print(
            f"\n2) Stepwise selection: q < {args.alpha} AND (|log2FC| > threshold OR eta²-H > threshold), "
            f"threshold starting from ({args.log2fc_threshold}, {args.eta2_threshold}) [tier 0] and lowered "
            f"up to {args.n_steps} times (step {args.log2fc_step}/{args.eta2_step}, floor "
            f"{args.min_log2fc_threshold}/{args.min_eta2_threshold}) for analytes that don't pass..."
        )
        selected, excluded = select_stepwise(
            merged, region_order, args.alpha, args.log2fc_threshold, args.eta2_threshold,
            args.log2fc_step, args.eta2_step, args.n_steps,
            args.min_log2fc_threshold, args.min_eta2_threshold,
        )
        suffix = "stepwise"
        below_reason = (
            f"below threshold even at the most permissive tier "
            f"(|log2FC| <= {args.min_log2fc_threshold} AND eta2 <= {args.min_eta2_threshold})"
        )
    elif args.top_n_per_region is not None:
        print(f"\n2) Selection: top {args.top_n_per_region} m/z per region by q-value (among q < {args.alpha})...")
        selected = select_top_n_per_region(merged, region_order, args.alpha, args.top_n_per_region)
        suffix = f"top{args.top_n_per_region}perregion"
        below_reason = f"not in the top {args.top_n_per_region} of its best region"
    else:
        print(
            f"\n2) Selection: q < {args.alpha} AND (|log2FC| > {args.log2fc_threshold} "
            f"OR eta²-H > {args.eta2_threshold})..."
        )
        selected = select_by_threshold(
            merged, region_order, args.alpha, args.log2fc_threshold, args.eta2_threshold
        )
        suffix = "threshold"
        below_reason = f"below threshold (|log2FC| <= {args.log2fc_threshold} AND eta2 <= {args.eta2_threshold})"
    print(f"   {len(selected)}/{fdr_df['mz'].nunique()} analytes selected")

    not_selected = build_not_selected_table(fdr_df, merged, selected, args.alpha, below_reason)
    if not not_selected.empty:
        print(f"\n   {len(not_selected)} analytes NOT selected:")
        for reason, sub in not_selected.groupby("reason", sort=False):
            print(f"   - {reason} ({len(sub)}): " + ", ".join(f"{mz:.3f}" for mz in sub["mz"]))
        not_selected_path = outdir / "tables" / f"characterizing_analytes_{suffix}_not_selected.csv"
        not_selected.to_csv(not_selected_path, index=False)
        print(f"   Full list with q-value / effect size / log2FC: {not_selected_path}")

    if args.stepwise:
        tier_counts = selected["step"].value_counts().sort_index()
        legend_lines = ["Stepwise thresholds actually used (T# = tier):"]
        tier_rows = []
        for step in range(args.n_steps + 1):
            lf_th = round(max(args.log2fc_threshold - step * args.log2fc_step, args.min_log2fc_threshold), 6)
            eta_th = round(max(args.eta2_threshold - step * args.eta2_step, args.min_eta2_threshold), 6)
            count = int(tier_counts.get(float(step), 0))
            tier_rows.append({"tier": f"T{step}", "log2fc_threshold": lf_th, "eta2_threshold": eta_th, "n_analytes": count})
            if count > 0:
                legend_lines.append(f"T{step}: log2FC>{lf_th:.2f} OR eta²>{eta_th:.3f} ({count} analytes)")
        n_excluded = len(excluded) if excluded is not None else 0
        tier_rows.append({
            "tier": "excluded", "log2fc_threshold": args.min_log2fc_threshold,
            "eta2_threshold": args.min_eta2_threshold, "n_analytes": n_excluded,
        })
        if n_excluded > 0:
            legend_lines.append(
                f"Excluded even at the most permissive tier ({n_excluded}): "
                + ", ".join(f"{mz:.3f}" for mz in excluded["mz"])
            )
        tier_legend_text = "\n".join(legend_lines)
        print("\n" + tier_legend_text)

        tier_summary_path = outdir / "tables" / "characterizing_analytes_stepwise_tiers.csv"
        pd.DataFrame(tier_rows).to_csv(tier_summary_path, index=False)
        print(f"\nPer-tier threshold table: {tier_summary_path}")
        if n_excluded > 0:
            excluded.to_csv(outdir / "tables" / "characterizing_analytes_stepwise_excluded.csv", index=False)

    out_path = outdir / "tables" / f"characterizing_analytes_{suffix}.csv"
    selected.to_csv(out_path, index=False)

    print("\n--- Selected analytes, by characterized region ---")
    for region in region_order:
        sub = selected[selected["best_region"] == region]
        print(f"\n{region} ({len(sub)} analytes):")
        print(sub[["mz", "q_value", "effect_size", "best_region_log2fc"]].to_string(index=False))

    if selected.empty:
        print("\nNo analyte satisfies both criteria: no figure generated. "
              "Try loosening the thresholds (--log2fc-threshold, --eta2-threshold).")
        return

    print("\n3) Generating dot plot...")
    out_name = f"characterizing_analytes_{suffix}_dotplot.svg"
    plot_dotplot(selected, region_order, outdir, out_name=out_name, tier_legend_text=tier_legend_text)

    print(f"\nDone. Table: {out_path}")
    print(f"Figure: {outdir / 'figures' / out_name}")


if __name__ == "__main__":
    main()
