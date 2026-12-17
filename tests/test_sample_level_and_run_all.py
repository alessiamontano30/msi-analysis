"""
Tests for the per-sample (MetaboAnalyst-style) analysis and the one-command `run-all`.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from msi_stats.analysis import detect_config
from msi_stats.sample_level import (
    build_sample_matrix,
    default_group,
    match_average_columns,
    permanova,
    run_plsda,
)


def run(command: str, args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "msi_stats.cli", command, *args],
                          capture_output=True, text=True, cwd=cwd)


def write_average_only_dataset(base: Path, n_per_group: int = 3, n_mz: int = 12, seed: int = 1) -> Path:
    """Average file for 2 groups (A_*, B_*) where the first 3 m/z are 4x higher in group B.
    Region files are listed in the config but not needed by sample-level."""
    rng = np.random.default_rng(seed)
    regions = [f"A_{i}" for i in range(1, n_per_group + 1)] + [f"B_{i}" for i in range(1, n_per_group + 1)]
    mz = [100.0 + 10 * i for i in range(n_mz)]
    values = rng.lognormal(mean=2.0, sigma=0.1, size=(len(regions), n_mz))
    values[n_per_group:, :3] *= 4
    cols = [f"Average intensity (Peak Area) - {r} - Total Ion Count" for r in regions]
    lines = ["# synthetic average", "m/z;Interval Width (+/- Da);Color;Name;" + ";".join(cols)]
    for j, m in enumerate(mz):
        lines.append(f"{m};0.02;#000000;;" + ";".join(f"{v:.5f}" for v in values[:, j]))
    (base / "avg.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cfg = {"region_files": {r: f"{r}-Total Ion Count.csv" for r in regions}, "average_file": "avg.csv"}
    config = base / "cfg.json"
    config.write_text(json.dumps(cfg), encoding="utf-8")
    return config


def test_default_group():
    assert default_group("IR_6") == "IR"
    assert default_group("IRP_25") == "IRP"
    assert default_group("SH_a_3") == "SH_a"
    assert default_group("control") == "control"


def test_match_average_columns_by_label_and_by_file_name():
    assert match_average_columns({"IR_6": "IR_6-Total Ion Count.csv"}, ["IR_6", "IR_11"]) == {"IR_6": "IR_6"}
    # config label differs from the SCiLS name: falls back to the file name
    assert match_average_columns(
        {"tumor_1": "reg seg 1234 tes tot-Total Ion Count.csv"}, ["1234", "5678"]
    ) == {"tumor_1": "1234"}
    with pytest.raises(SystemExit):
        match_average_columns({"X_1": "X_1-Total Ion Count.csv"}, ["IR_6"])


def test_build_sample_matrix_imputes_like_metaboanalyst():
    avg = pd.DataFrame({"mz": [100.0, 200.0], "avg_A_1": [4.0, 0.0], "avg_A_2": [2.0, 10.0]})
    x, labels, n_imputed = build_sample_matrix(
        avg, {"A_1": "A_1.csv", "A_2": "A_2.csv"}, {"A_1": "g1", "A_2": "g2"})
    assert n_imputed == 1
    assert x.loc["A_1", "200.000"] == pytest.approx(10.0 / 5)  # 1/5 of the m/z's min positive
    assert labels.to_dict() == {"A_1": "g1", "A_2": "g2"}


def test_permanova_detects_separated_groups_and_not_random_ones():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(8, 5))
    labels = np.array(["a"] * 4 + ["b"] * 4)
    shifted = x.copy()
    shifted[4:] += 5
    assert permanova(shifted, labels, 999, 0)["p_value"] < 0.05
    assert permanova(x, labels, 999, 0)["p_value"] > 0.05


def test_plsda_cross_validation_on_separable_data():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(12, 6))  # 6 + 6: enough distinct label permutations for p < 0.05
    x[6:, 0] += 4
    scaled = pd.DataFrame(x, columns=[f"{100 + i}.000" for i in range(6)])
    labels = pd.Series(["a"] * 6 + ["b"] * 6)
    res = run_plsda(scaled, labels, n_comp=2, n_perm=99, seed=0)
    assert res["loocv_accuracy"] == 1.0
    assert res["p_accuracy"] < 0.05
    assert res["vip"].idxmax() == "100.000"


def test_sample_level_cli_end_to_end(tmp_path):
    config = write_average_only_dataset(tmp_path)
    result = run("sample-level", ["--basedir", str(tmp_path), "--config", "cfg.json",
                                  "--outdir", "out", "--n-permutations", "50",
                                  "--permanova-permutations", "199"])
    assert result.returncode == 0, result.stdout + result.stderr
    out = tmp_path / "out"
    uni = pd.read_csv(out / "tables" / "univariate_per_mz.csv")
    assert set(uni.head(3)["mz"]) == {100.0, 110.0, 120.0}  # the 3 m/z changed in group B
    for name in ["metaboanalyst_input.csv", "volcano_A_vs_B.csv", "plsda_vip.csv", "permanova.csv",
                 "random_forest_importance.csv", "kmeans_vs_groups.csv", "group_markers.csv",
                 "anova_per_PC.csv", "tukey_posthoc_per_PC.csv", "group_medians_scaled.csv",
                 "characterizing_analytes_stepwise.csv", "characterizing_analytes_stepwise_roc_auc.csv"]:
        assert (out / "tables" / name).exists(), name
    for name in ["score_plot_PC1_PC2.svg", "volcano_A_vs_B.svg", "plsda_scores.svg",
                 "heatmap_clustered_all_mz.svg", "boxplots_top_mz.svg", "score_plot_PC1_PC3.svg",
                 "loading_plot.svg", "heatmap_groups_median.svg", "fdr_per_analyte.svg", "group_markers.svg",
                 "characterizing_analytes_stepwise_dotplot.svg", "characterizing_analytes_stepwise_roc.svg"]:
        assert (out / "figures" / name).exists(), name
    selected = pd.read_csv(out / "tables" / "characterizing_analytes_stepwise.csv")
    assert {100.0, 110.0, 120.0} <= set(selected["mz"])  # the 3 changed m/z (noise may add a false positive)
    assert set(selected.loc[selected["mz"] <= 120, "best_region"]) == {"B"}
    ma = pd.read_csv(out / "tables" / "metaboanalyst_input.csv")
    assert list(ma.columns[:2]) == ["Sample", "Group"]


def test_sample_level_explains_single_sample_groups(tmp_path):
    config = write_average_only_dataset(tmp_path, n_per_group=1)
    result = run("sample-level", ["--basedir", str(tmp_path), "--config", "cfg.json", "--outdir", "out"])
    assert result.returncode != 0
    assert "fewer than 2 samples" in result.stdout + result.stderr


def test_detect_config_finds_regions_and_average(synthetic_dataset, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(synthetic_dataset["base_dir"], data,
                    ignore=shutil.ignore_patterns("msi_config.json", "custom_out"))
    (data / "notes.csv").write_text("a;b\n1;2\n", encoding="utf-8")  # unrelated CSV: ignored
    cfg = detect_config(data)
    assert cfg["average_file"] == "region_average.csv"
    assert set(cfg["region_files"]) == {"region_test1", "region_test2", "region_test3"}


def test_run_all_pixel_part_from_any_folder(synthetic_dataset, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(synthetic_dataset["base_dir"], data,
                    ignore=shutil.ignore_patterns("msi_config.json", "custom_out"))
    results = tmp_path / "results"
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    result = run("run-all", [str(data), "--results-dir", str(results), "--skip-samples",
                             "--skip-tsne", "--skip-umap", "--no-open"], cwd=elsewhere)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    summary = (results / "run_summary.txt").read_text(encoding="utf-8")
    assert "All steps completed." in summary
    assert (results / "1_pixel" / "figures" / "heatmap_all_mz.svg").exists()
    assert (results / "1_pixel" / "tables" / "characterizing_analytes_stepwise.csv").exists()
    assert (results / "msi_config_used.json").exists()
    # part 3 runs even when no m/z is a lipid (the synthetic peaks are at m/z 100-350)
    assert (results / "3_lipids" / "tables" / "lipid_annotation.csv").exists()
    assert (results / "3_lipids" / "tables" / "characterizing_analytes_stepwise_lipids.csv").exists()


def test_run_all_skips_only_dependent_steps(synthetic_dataset, tmp_path):
    """An average file that breaks `analyze` must skip the heatmaps (which need its output),
    not abort the whole run."""
    data = tmp_path / "data"
    shutil.copytree(synthetic_dataset["base_dir"], data,
                    ignore=shutil.ignore_patterns("msi_config.json", "custom_out"))
    cfg = detect_config(data)
    cfg["region_files"]["region_test1"] = "missing-Total Ion Count.csv"  # analyze & co. will fail
    (data / "msi_config.json").write_text(json.dumps(cfg), encoding="utf-8-sig")  # BOM, like Notepad
    results = tmp_path / "results"
    result = run("run-all", [str(data), "--results-dir", str(results), "--skip-samples",
                             "--skip-tsne", "--skip-umap", "--no-open"])
    summary = (results / "run_summary.txt").read_text(encoding="utf-8")
    assert result.returncode == 1
    assert "heatmap" in summary and "SKIPPED" in summary
    assert "region-markers" in summary  # independent step still attempted


def test_run_all_only_lipids_with_custom_ppm(synthetic_dataset, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(synthetic_dataset["base_dir"], data,
                    ignore=shutil.ignore_patterns("msi_config.json", "custom_out"))
    results = tmp_path / "results"
    result = run("run-all", [str(data), "--only", "lipids", "--ppm", "7",
                             "--results-dir", str(results), "--no-open"])
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    summary = (results / "run_summary.txt").read_text(encoding="utf-8")
    assert "7 ppm" in summary
    assert (results / "3_lipids" / "tables" / "lipid_annotation.csv").exists()
    assert not (results / "1_pixel").exists() and not (results / "2_samples").exists()
    assert "--ppm 7" in (results / "logs" / "lipids.log").read_text(encoding="utf-8") or \
        "7 ppm" in (results / "logs" / "lipids.log").read_text(encoding="utf-8")


def test_run_all_only_spatial_without_imzml_says_so(synthetic_dataset, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(synthetic_dataset["base_dir"], data,
                    ignore=shutil.ignore_patterns("msi_config.json", "custom_out"))
    result = run("run-all", [str(data), "--only", "spatial", "--results-dir", str(tmp_path / "r"), "--no-open"])
    assert result.returncode != 0
    assert "no imzML files" in result.stdout + result.stderr


def test_run_all_rejects_unknown_analysis(synthetic_dataset, tmp_path):
    result = run("run-all", [str(synthetic_dataset["base_dir"]), "--only", "annotation", "--no-open"])
    assert result.returncode != 0
    assert "invalid choice" in result.stderr
