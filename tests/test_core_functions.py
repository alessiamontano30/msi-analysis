"""
Unit tests for the pure/fast functions in script/pca_msi_analysis.py: m/z grouping,
config loading, and the log2 + auto-scaling preprocessing. These don't need the synthetic
CSV files on disk (except load_run_config's file-based branch and the parsing functions,
which do use the synthetic_dataset fixture from conftest.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pca_msi_analysis import (
    _group_fine_mz,
    load_run_config,
    load_average_file,
    load_region_pixel_matrix,
    build_pixel_dataset,
    preprocess,
    DEFAULT_REGION_FILES,
    DEFAULT_AVERAGE_FILE,
)


def test_group_fine_mz_splits_on_gap():
    fine_mz = np.array([100.0, 100.01, 100.02, 150.0, 150.01, 200.0])
    groups = _group_fine_mz(fine_mz, gap_da=0.05)
    assert len(groups) == 3
    assert list(groups[0]) == [0, 1, 2]
    assert list(groups[1]) == [3, 4]
    assert list(groups[2]) == [5]


def test_group_fine_mz_single_group_when_all_close():
    fine_mz = np.array([100.0, 100.01, 100.02, 100.03])
    groups = _group_fine_mz(fine_mz, gap_da=0.05)
    assert len(groups) == 1
    assert list(groups[0]) == [0, 1, 2, 3]


def test_load_run_config_defaults_without_config_path(tmp_path):
    cfg = load_run_config(None, tmp_path)
    assert cfg["region_files"] == DEFAULT_REGION_FILES
    assert cfg["average_file"] == DEFAULT_AVERAGE_FILE
    assert cfg["pseudocount"] == 1.0


def test_load_run_config_reads_json_and_fills_optional_defaults(synthetic_dataset):
    cfg = load_run_config(synthetic_dataset["config_path"], synthetic_dataset["base_dir"])
    assert set(cfg["region_files"].keys()) == set(synthetic_dataset["region_labels"])
    assert cfg["average_file"] == "region_average.csv"
    assert cfg["mz_gap_da"] == 0.05
    assert cfg["mz_match_tol_da"] == 0.01
    assert cfg["pseudocount"] == 1.0


def test_load_average_file_parses_nominal_mz_and_avg_columns(synthetic_dataset):
    avg_df = load_average_file(synthetic_dataset["base_dir"] / "region_average.csv")
    assert len(avg_df) == synthetic_dataset["n_peaks"]
    assert list(avg_df["mz"]) == synthetic_dataset["nominal_mz"]
    avg_cols = [c for c in avg_df.columns if c.startswith("avg_")]
    assert len(avg_cols) == len(synthetic_dataset["region_labels"])


def test_load_region_pixel_matrix_groups_fine_columns_correctly(synthetic_dataset):
    cfg = load_run_config(synthetic_dataset["config_path"], synthetic_dataset["base_dir"])
    avg_df = load_average_file(synthetic_dataset["base_dir"] / cfg["average_file"])
    nominal_mz = avg_df["mz"].to_numpy()

    label, fname = next(iter(cfg["region_files"].items()))
    df = load_region_pixel_matrix(
        synthetic_dataset["base_dir"] / fname, label, nominal_mz,
        gap_da=cfg["mz_gap_da"], match_tol_da=cfg["mz_match_tol_da"],
    )
    assert len(df) == synthetic_dataset["n_pixels_per_region"]
    assert df["Region"].unique().tolist() == [label]
    mz_cols = [c for c in df.columns if c not in ("Region", "Spot")]
    assert len(mz_cols) == synthetic_dataset["n_peaks"]


def test_build_pixel_dataset_combines_all_regions(synthetic_dataset):
    cfg = load_run_config(synthetic_dataset["config_path"], synthetic_dataset["base_dir"])
    combined, avg_df = build_pixel_dataset(
        cfg["region_files"], cfg["average_file"], synthetic_dataset["base_dir"],
        gap_da=cfg["mz_gap_da"], match_tol_da=cfg["mz_match_tol_da"],
    )
    expected_total = synthetic_dataset["n_pixels_per_region"] * len(synthetic_dataset["region_labels"])
    assert len(combined) == expected_total
    assert set(combined["Region"].unique()) == set(synthetic_dataset["region_labels"])


def test_preprocess_log2_autoscaling_zero_mean_unit_std():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.uniform(1, 100, size=(200, 4)), columns=["1.0", "2.0", "3.0", "4.0"])
    x_scaled, mean_log2, std_log2 = preprocess(df, list(df.columns), pseudocount=1.0)

    # auto-scaling: each column should end up ~zero mean, ~unit std (ddof=1, matching preprocess)
    np.testing.assert_allclose(x_scaled.mean(axis=0), 0.0, atol=1e-10)
    np.testing.assert_allclose(x_scaled.std(axis=0, ddof=1), 1.0, atol=1e-10)
    assert len(mean_log2) == 4
    assert len(std_log2) == 4


def test_preprocess_handles_constant_column_without_dividing_by_zero():
    df = pd.DataFrame({"1.0": [5.0] * 50, "2.0": np.linspace(1, 100, 50)})
    x_scaled, _, std_log2 = preprocess(df, ["1.0", "2.0"], pseudocount=1.0)
    # preprocess() returns the already-guarded std (1.0, not the true pre-guard 0.0) since
    # that's the value it actually divided by — this is what prevents the div-by-zero.
    assert std_log2["1.0"] == 1.0
    assert np.all(np.isfinite(x_scaled[:, 0]))  # no inf/nan for the constant column
    np.testing.assert_allclose(x_scaled[:, 0], 0.0)  # constant column ends up exactly zero
