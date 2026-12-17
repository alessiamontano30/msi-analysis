"""
Unit tests for the pure/fast functions in msi_stats.analysis: m/z grouping, config loading,
and the log2 + auto-scaling preprocessing. These don't need the synthetic CSV files on disk
(except load_run_config's file-based branch and the parsing functions, which do use the
synthetic_dataset fixture from conftest.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import pytest

from msi_stats.analysis import (
    _group_fine_mz,
    _group_fine_mz_by_interval,
    load_run_config,
    load_average_file,
    load_region_pixel_matrix,
    build_pixel_dataset,
    preprocess,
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


def test_group_fine_mz_by_interval_assigns_columns_to_peak_windows():
    nominal_mz = np.array([100.0, 100.5, 150.0])
    width_da = np.array([0.02, 0.02, 0.04])
    # 100.021 sits just outside 100.0 +/- 0.02, but within the half-step margin
    fine_mz = np.array([99.981, 99.991, 100.001, 100.011, 100.021, 100.49, 100.50, 100.51,
                        149.97, 149.98, 149.99, 150.0, 150.01, 150.02, 150.03])
    groups = _group_fine_mz_by_interval(fine_mz, nominal_mz, width_da)
    assert [list(g) for g in groups] == [[0, 1, 2, 3, 4], [5, 6, 7], list(range(8, 15))]


def test_group_fine_mz_by_interval_rejects_orphan_column():
    nominal_mz = np.array([100.0, 150.0])
    width_da = np.array([0.02, 0.02])
    fine_mz = np.array([99.99, 100.0, 100.01, 125.0, 149.99, 150.0, 150.01])
    with pytest.raises(ValueError, match="outside every peak interval: 125.0000"):
        _group_fine_mz_by_interval(fine_mz, nominal_mz, width_da)


def test_group_fine_mz_by_interval_rejects_overlapping_peaks():
    nominal_mz = np.array([100.0, 100.03])
    width_da = np.array([0.02, 0.02])
    fine_mz = np.array([99.99, 100.0, 100.01, 100.02, 100.03, 100.04])
    with pytest.raises(ValueError, match="more than one peak interval"):
        _group_fine_mz_by_interval(fine_mz, nominal_mz, width_da)


def test_load_run_config_without_config_path_detects_files(synthetic_dataset, tmp_path):
    """No --config and no msi_config.json: the SCiLS exports in the folder are recognized."""
    import shutil
    data = tmp_path / "data"
    shutil.copytree(synthetic_dataset["base_dir"], data,
                    ignore=shutil.ignore_patterns("msi_config.json", "custom_out"))
    cfg = load_run_config(None, data)
    # labels come from the file names when detected automatically
    assert len(cfg["region_files"]) == len(synthetic_dataset["region_labels"])
    assert all(f.endswith("-Total Ion Count.csv") for f in cfg["region_files"].values())
    assert cfg["average_file"] == "region_average.csv"
    assert cfg["pseudocount"] == 1.0


def test_load_run_config_without_config_path_uses_msi_config_json(synthetic_dataset):
    base = synthetic_dataset["base_dir"]
    if not (base / "msi_config.json").exists():
        pytest.skip("fixture has no msi_config.json")
    cfg = load_run_config(None, base)
    assert set(cfg["region_files"]) == set(synthetic_dataset["region_labels"])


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
    assert (avg_df["width_da"] == 0.02).all()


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


def test_load_region_pixel_matrix_interval_and_gap_grouping_agree(synthetic_dataset):
    base_dir = synthetic_dataset["base_dir"]
    cfg = load_run_config(synthetic_dataset["config_path"], base_dir)
    avg_df = load_average_file(base_dir / cfg["average_file"])
    label, fname = next(iter(cfg["region_files"].items()))

    by_interval = load_region_pixel_matrix(
        base_dir / fname, label, avg_df["mz"].to_numpy(), width_da=avg_df["width_da"].to_numpy()
    )
    by_gap = load_region_pixel_matrix(
        base_dir / fname, label, avg_df["mz"].to_numpy(),
        gap_da=cfg["mz_gap_da"], match_tol_da=cfg["mz_match_tol_da"],
    )
    pd.testing.assert_frame_equal(by_interval, by_gap)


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


def test_avg_columns_match_whole_region_names():
    from msi_stats.region_markers import map_avg_cols_to_labels

    files = {"IR_11": "IR_11-Total Ion Count.csv", "IR_1": "IR_1-Total Ion Count.csv",
             "IRP_1": "IRP_1-Total Ion Count.csv"}
    assert map_avg_cols_to_labels(["avg_IR_1", "avg_IR_11", "avg_IRP_1"], files) == {
        "avg_IR_1": "IR_1", "avg_IR_11": "IR_11", "avg_IRP_1": "IRP_1"}
    seg = {"reg seg 28711 tes tot": "reg seg 28711 tes tot-Total Ion Count.csv"}
    assert map_avg_cols_to_labels(["avg_28711"], seg) == {"avg_28711": "reg seg 28711 tes tot"}


def test_avg_columns_matching_no_region_file_stop_with_a_clear_message():
    import pytest
    from msi_stats.region_markers import map_avg_cols_to_labels

    with pytest.raises(SystemExit, match="same SCiLS export"):
        map_avg_cols_to_labels(["avg_A", "avg_B"], {"IR_6": "IR_6-Total Ion Count.csv"})


def test_numeric_region_names_survive_the_intermediate_tables(tmp_path):
    from msi_stats.analysis import read_labelled_table

    path = tmp_path / "t.csv"
    path.write_text("mz,region,log2fc\n100.1,101,0.5\n100.1,NA,\n", encoding="utf-8")
    df = read_labelled_table(path, ["region"])
    assert df["region"].tolist() == ["101", "NA"]
    assert df["log2fc"].isna().tolist() == [False, True]
