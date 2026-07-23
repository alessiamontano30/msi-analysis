"""
End-to-end integration test: runs all 11 pipeline scripts, in their documented dependency
order, as real subprocesses against the synthetic dataset (see conftest.py) — exactly how a
user (or pipeline_app.py) would invoke them. Fast (small synthetic data), but exercises every
script's CLI, its imports from the other scripts, and its actual file I/O.

A single test function is used (rather than one per script) because the steps genuinely
depend on each other's output files in this order; if a step fails, pytest's assertion
message identifies exactly which command and stdout/stderr caused it.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd


def run_script(script_dir: Path, script_name: str, args: list[str]) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(script_dir / script_name)] + args
    return subprocess.run(cmd, cwd=script_dir, capture_output=True, text=True)


def assert_ok(result: subprocess.CompletedProcess, script_name: str):
    assert result.returncode == 0, (
        f"{script_name} exited with code {result.returncode}\n"
        f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    )


def test_full_pipeline_runs_end_to_end(tmp_path, synthetic_dataset, script_dir):
    base_dir = str(synthetic_dataset["base_dir"])
    config_path = str(synthetic_dataset["config_path"])
    outdir = tmp_path / "pca_output"
    common_args = ["--basedir", base_dir, "--outdir", str(outdir), "--config", config_path]

    # 1) Core PCA step - everything else in this test depends on its output files.
    result = run_script(script_dir, "pca_msi_analysis.py", common_args)
    assert_ok(result, "pca_msi_analysis.py")
    for expected in ["tables/pca_scores.csv", "tables/pca_loadings_top.csv", "figures/scree_plot.svg"]:
        assert (outdir / expected).exists(), f"missing {expected} after pca_msi_analysis.py"

    scores = pd.read_csv(outdir / "tables" / "pca_scores.csv")
    expected_n = synthetic_dataset["n_pixels_per_region"] * len(synthetic_dataset["region_labels"])
    assert len(scores) == expected_n
    assert set(scores["Region"].unique()) == set(synthetic_dataset["region_labels"])

    # 2) Heatmaps (depend on pca_loadings_top.csv / pca_scores.csv from step 1)
    top_loadings = str(outdir / "tables" / "pca_loadings_top.csv")
    pca_scores = str(outdir / "tables" / "pca_scores.csv")

    result = run_script(script_dir, "pca_heatmap.py", common_args + ["--top-loadings", top_loadings])
    assert_ok(result, "pca_heatmap.py")
    assert (outdir / "figures" / "heatmap_all_mz.svg").exists()

    result = run_script(
        script_dir, "pca_heatmap_replicates.py",
        common_args + ["--top-loadings", top_loadings, "--pca-scores", pca_scores],
    )
    assert_ok(result, "pca_heatmap_replicates.py")
    assert (outdir / "figures" / "heatmap_replicates_pc1order.svg").exists()
    assert (outdir / "figures" / "heatmap_replicates_kmeans.svg").exists()

    result = run_script(
        script_dir, "pca_heatmap_replicates_clustered.py",
        common_args + ["--top-loadings", top_loadings],
    )
    assert_ok(result, "pca_heatmap_replicates_clustered.py")
    assert (outdir / "figures" / "heatmap_replicates_trueclust_ward.svg").exists()

    # 3) Non-linear embeddings (independent of the other steps)
    result = run_script(script_dir, "pca_msi_tsne.py", common_args)
    assert_ok(result, "pca_msi_tsne.py")
    assert (outdir / "tables" / "tsne_embedding.csv").exists()

    result = run_script(script_dir, "pca_msi_umap.py", common_args)
    assert_ok(result, "pca_msi_umap.py")
    assert (outdir / "tables" / "umap_embedding.csv").exists()
    assert (outdir / "tables" / "umap_region_separation.csv").exists()

    # 4) Per-analyte statistics (fdr_pseudobulk and region_markers are hard dependencies of
    #    characterizing_analytes below)
    result = run_script(script_dir, "pca_msi_fdr.py", common_args)
    assert_ok(result, "pca_msi_fdr.py")
    assert (outdir / "tables" / "fdr_per_analyte.csv").exists()

    result = run_script(script_dir, "pca_msi_fdr_pseudobulk.py", common_args)
    assert_ok(result, "pca_msi_fdr_pseudobulk.py")
    fdr_pseudobulk_path = outdir / "tables" / "fdr_pseudobulk_per_analyte.csv"
    assert fdr_pseudobulk_path.exists()

    result = run_script(script_dir, "pca_msi_region_markers.py", common_args)
    assert_ok(result, "pca_msi_region_markers.py")
    region_markers_path = outdir / "tables" / "region_markers.csv"
    assert region_markers_path.exists()

    # 5) Characterizing analytes (stepwise mode) + ROC — both read the CSVs from step 4,
    #    they do not recompute anything.
    result = run_script(
        script_dir, "pca_msi_characterizing_analytes.py",
        common_args + [
            "--stepwise",
            "--fdr-table", str(fdr_pseudobulk_path),
            "--markers-table", str(region_markers_path),
        ],
    )
    assert_ok(result, "pca_msi_characterizing_analytes.py")
    analytes_path = outdir / "tables" / "characterizing_analytes_stepwise.csv"
    assert analytes_path.exists()
    selected = pd.read_csv(analytes_path)
    assert "best_region" in selected.columns

    if len(selected) > 0:
        result = run_script(
            script_dir, "pca_msi_characterizing_analytes_roc.py",
            common_args + ["--analytes-table", str(analytes_path)],
        )
        assert_ok(result, "pca_msi_characterizing_analytes_roc.py")
        assert (outdir / "tables" / "characterizing_analytes_roc_auc.csv").exists()
        assert (outdir / "figures" / "characterizing_analytes_roc.svg").exists()
