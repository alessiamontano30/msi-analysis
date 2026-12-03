"""
Regression tests for datasets with many regions: `msi-stats heatmap` and `heatmap-replicates`
used to crash with a KeyError from the 7th region on (the heatmap after saving its CSV), and the
other plots reused the same colors for different regions.
"""

from __future__ import annotations

import itertools
import json
import subprocess
import sys

import pandas as pd
import pytest

from msi_stats.analysis import REGION_PALETTE, region_palette


@pytest.mark.parametrize("n_regions", [1, 6, 14, 20, 35])
def test_region_palette_gives_one_distinct_color_per_region(n_regions):
    colors = region_palette(n_regions)
    assert len(colors) == n_regions
    assert len(set(colors)) == n_regions


def test_region_palette_keeps_colors_of_existing_figures():
    assert region_palette(4) == ["#1f78b4", "#e31a1c", "#33a02c", "#ff7f00"]
    assert region_palette(14) == REGION_PALETTE[:14]


@pytest.fixture
def many_regions_args(tmp_path, synthetic_dataset):
    config = json.loads(synthetic_dataset["config_path"].read_text(encoding="utf-8"))
    files = itertools.cycle(config["region_files"].values())
    config["region_files"] = {f"R{i}": next(files) for i in range(1, 15)}
    config_path = tmp_path / "msi_config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    top_loadings = tmp_path / "pca_loadings_top.csv"
    pd.DataFrame({"mz": synthetic_dataset["nominal_mz"]}).to_csv(top_loadings, index=False)

    return [
        "--basedir", str(synthetic_dataset["base_dir"]), "--outdir", str(tmp_path / "out"),
        "--config", str(config_path), "--top-loadings", str(top_loadings),
    ]


def run_command(command: str, args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "msi_stats.cli", command] + args, capture_output=True, text=True
    )


def test_heatmap_with_14_regions(tmp_path, many_regions_args):
    result = run_command("heatmap", many_regions_args)

    assert result.returncode == 0, result.stderr
    outdir = tmp_path / "out"
    assert (outdir / "figures" / "heatmap_all_mz.svg").exists()
    assert (outdir / "figures" / "heatmap_all_mz.png").exists()
    data = pd.read_csv(outdir / "tables" / "heatmap_data_all.csv", index_col=0)
    assert data.shape[1] == 14


def test_heatmap_replicates_with_14_regions(tmp_path, many_regions_args):
    result = run_command("heatmap-replicates", many_regions_args + ["--order-method", "kmeans"])

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "out" / "figures" / "heatmap_replicates_kmeans.svg").exists()
