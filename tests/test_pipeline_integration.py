"""
End-to-end integration test: runs all 11 msi-stats CLI subcommands, in their documented
dependency order, as real subprocesses against the synthetic dataset (see conftest.py) —
exactly how a user (or pipeline_app.py) would invoke them via `python -m msi_stats.cli
<command>`. Fast (small synthetic data), but exercises every command's CLI, its imports from
the other modules, and its actual file I/O.

A single test function is used (rather than one per command) because the steps genuinely
depend on each other's output files in this order; if a step fails, pytest's assertion
message identifies exactly which command and stdout/stderr caused it.
"""

from __future__ import annotations

import subprocess
import sys

import pandas as pd


def run_command(command: str, args: list[str]) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "msi_stats.cli", command] + args
    return subprocess.run(cmd, capture_output=True, text=True)


def assert_ok(result: subprocess.CompletedProcess, command: str):
    assert result.returncode == 0, (
        f"msi-stats {command} exited with code {result.returncode}\n"
        f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    )


def test_full_pipeline_runs_end_to_end(tmp_path, synthetic_dataset):
    base_dir = str(synthetic_dataset["base_dir"])
    config_path = str(synthetic_dataset["config_path"])
    outdir = tmp_path / "pca_output"
    common_args = ["--basedir", base_dir, "--outdir", str(outdir), "--config", config_path]

    # 1) Core PCA step - everything else in this test depends on its output files.
    result = run_command("analyze", common_args)
    assert_ok(result, "analyze")
    for expected in ["tables/pca_scores.csv", "tables/pca_loadings_top.csv", "figures/scree_plot.svg"]:
        assert (outdir / expected).exists(), f"missing {expected} after 'msi-stats analyze'"

    scores = pd.read_csv(outdir / "tables" / "pca_scores.csv")
    expected_n = synthetic_dataset["n_pixels_per_region"] * len(synthetic_dataset["region_labels"])
    assert len(scores) == expected_n
    assert set(scores["Region"].unique()) == set(synthetic_dataset["region_labels"])

    # 2) Heatmaps (depend on pca_loadings_top.csv / pca_scores.csv from step 1)
    top_loadings = str(outdir / "tables" / "pca_loadings_top.csv")
    pca_scores = str(outdir / "tables" / "pca_scores.csv")

    result = run_command("heatmap", common_args + ["--top-loadings", top_loadings])
    assert_ok(result, "heatmap")
    assert (outdir / "figures" / "heatmap_all_mz.svg").exists()

    result = run_command(
        "heatmap-replicates",
        common_args + ["--top-loadings", top_loadings, "--pca-scores", pca_scores],
    )
    assert_ok(result, "heatmap-replicates")
    assert (outdir / "figures" / "heatmap_replicates_pc1order.svg").exists()
    assert (outdir / "figures" / "heatmap_replicates_kmeans.svg").exists()

    result = run_command(
        "heatmap-replicates-clustered",
        common_args + ["--top-loadings", top_loadings],
    )
    assert_ok(result, "heatmap-replicates-clustered")
    assert (outdir / "figures" / "heatmap_replicates_trueclust_ward.svg").exists()

    # 3) Non-linear embeddings (independent of the other steps)
    result = run_command("tsne", common_args)
    assert_ok(result, "tsne")
    assert (outdir / "tables" / "tsne_embedding.csv").exists()

    result = run_command("umap", common_args)
    assert_ok(result, "umap")
    assert (outdir / "tables" / "umap_embedding.csv").exists()
    assert (outdir / "tables" / "umap_region_separation.csv").exists()

    # 4) Per-analyte statistics (fdr-pseudobulk and region-markers are hard dependencies of
    #    characterizing-analytes below)
    result = run_command("fdr", common_args)
    assert_ok(result, "fdr")
    assert (outdir / "tables" / "fdr_per_analyte.csv").exists()

    result = run_command("fdr-pseudobulk", common_args)
    assert_ok(result, "fdr-pseudobulk")
    fdr_pseudobulk_path = outdir / "tables" / "fdr_pseudobulk_per_analyte.csv"
    assert fdr_pseudobulk_path.exists()

    result = run_command("region-markers", common_args)
    assert_ok(result, "region-markers")
    region_markers_path = outdir / "tables" / "region_markers.csv"
    assert region_markers_path.exists()

    # 5) Characterizing analytes (stepwise mode) + ROC — both read the CSVs from step 4,
    #    they do not recompute anything.
    result = run_command(
        "characterizing-analytes",
        common_args + [
            "--stepwise",
            "--fdr-table", str(fdr_pseudobulk_path),
            "--markers-table", str(region_markers_path),
        ],
    )
    assert_ok(result, "characterizing-analytes")
    analytes_path = outdir / "tables" / "characterizing_analytes_stepwise.csv"
    assert analytes_path.exists()
    selected = pd.read_csv(analytes_path)
    assert "best_region" in selected.columns

    if len(selected) > 0:
        result = run_command(
            "characterizing-analytes-roc",
            common_args + ["--analytes-table", str(analytes_path)],
        )
        assert_ok(result, "characterizing-analytes-roc")
        assert (outdir / "tables" / "characterizing_analytes_roc_auc.csv").exists()
        assert (outdir / "figures" / "characterizing_analytes_roc.svg").exists()
