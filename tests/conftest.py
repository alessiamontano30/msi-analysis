"""
Shared pytest fixtures: builds a small SYNTHETIC MSI dataset (not real data) that mimics the
SCiLS Lab export format used by script/pca_msi_analysis.py, so the pipeline can be exercised
end-to-end in seconds instead of minutes.

Format notes (must match what script/pca_msi_analysis.py expects):
  - Region file: a couple of leading comment lines, then a header row "m/z;<fine_mz_1>;...",
    then one data row per pixel: "<spot_id>;<intensity_1>;...". Read with index_col=0, so the
    first column becomes the pixel/spot index and the remaining headers are the fine m/z
    values (must be parseable as float).
  - Average file: same leading comment line, then a header row
    "m/z;Interval Width (+/- Da);Color;Name;Average intensity (Peak Area) - <token> - Total Ion Count;...",
    one data row per nominal m/z peak.

3 regions x 120 pixels, 6 nominal m/z peaks (spaced 50 Da apart, each made of 4 fine columns
0.01 Da apart) — small enough for every script to run in well under a second, big enough for
MiniBatchKMeans/t-SNE/UMAP/fastcluster to run without special-casing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# The pipeline scripts are standalone modules (not an installed package) that import each
# other assuming script/ is on sys.path (exactly how pipeline_app.py and the CLI usage in
# README.md run them: cwd=script/). Adding it once here lets every test file just
# `import pca_msi_analysis` directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "script"))

REGION_LABELS = ["R1_test1", "R2_test2", "R3_test3"]
REGION_TOKENS = ["test1", "test2", "test3"]  # embedded in file names, matched by region_markers.py
NOMINAL_MZ = [100.0, 150.0, 200.0, 250.0, 300.0, 350.0]
N_PIXELS_PER_REGION = 120
SEED = 0


def _region_filename(token: str) -> str:
    return f"region_{token}-Total Ion Count.csv"


def _fine_mz_columns(nominal_mz: list[float]) -> list[float]:
    offsets = [-0.015, -0.005, 0.005, 0.015]
    cols = []
    for mz in nominal_mz:
        cols.extend(round(mz + off, 3) for off in offsets)
    return cols


def _write_region_file(path: Path, fine_mz: list[float], intensities: np.ndarray):
    header = "m/z;" + ";".join(str(mz) for mz in fine_mz)
    lines = ["# Synthetic SCiLS-style export for automated tests", header]
    for spot_id, row in enumerate(intensities, start=1):
        lines.append(f"{spot_id};" + ";".join(f"{v:.4f}" for v in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_average_file(path: Path, nominal_mz: list[float], region_tokens: list[str], region_means: np.ndarray):
    avg_cols = [f"Average intensity (Peak Area) - {tok} - Total Ion Count" for tok in region_tokens]
    header = "m/z;Interval Width (+/- Da);Color;Name;" + ";".join(avg_cols)
    colors = ["#1f78b4", "#e31a1c", "#33a02c", "#ff7f00", "#6a3d9a", "#a6cee3"]
    lines = ["# Synthetic SCiLS-style average export for automated tests", header]
    for i, mz in enumerate(nominal_mz):
        means_str = ";".join(f"{v:.4f}" for v in region_means[:, i])
        lines.append(f"{mz};0.02;{colors[i % len(colors)]};;{means_str}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture(scope="session")
def synthetic_dataset(tmp_path_factory) -> dict:
    """Builds the synthetic region + average CSVs and a matching msi_config.json in a
    session-scoped temp folder. Returns a dict with the base_dir, config_path, and the
    expected region labels/pixel counts, for tests to assert against."""
    base_dir = tmp_path_factory.mktemp("synthetic_msi_data")
    rng = np.random.default_rng(SEED)
    fine_mz = _fine_mz_columns(NOMINAL_MZ)
    n_peaks = len(NOMINAL_MZ)

    # Region-specific signal on 2 of the 6 peaks (indices 0 and 3), so region-separation
    # statistics have something real to detect; the rest are noise-only (~equal across regions).
    region_files = {}
    all_region_means = np.zeros((len(REGION_LABELS), n_peaks))
    for r, (label, token) in enumerate(zip(REGION_LABELS, REGION_TOKENS)):
        base_level = np.array([10.0, 6.0, 8.0, 10.0, 7.0, 9.0])
        shift = np.zeros(n_peaks)
        shift[0] = r * 4.0    # peak 100.0: increasing across regions
        shift[3] = (2 - r) * 3.0  # peak 250.0: decreasing across regions
        peak_level = base_level + shift

        # each nominal peak's 4 fine columns share the same underlying pixel intensity
        # (small per-column jitter), matching how a real grouped peak behaves
        pixel_signal = rng.normal(loc=peak_level, scale=1.0, size=(N_PIXELS_PER_REGION, n_peaks))
        pixel_signal = np.clip(pixel_signal, 0.05, None)
        intensities = np.repeat(pixel_signal, 4, axis=1)
        intensities += rng.normal(scale=0.05, size=intensities.shape)
        intensities = np.clip(intensities, 0.01, None)

        fname = _region_filename(token)
        _write_region_file(base_dir / fname, fine_mz, intensities)
        region_files[label] = fname
        all_region_means[r] = pixel_signal.mean(axis=0)

    average_fname = "region_average.csv"
    _write_average_file(base_dir / average_fname, NOMINAL_MZ, REGION_TOKENS, all_region_means)

    config = {
        "region_files": region_files,
        "average_file": average_fname,
        "mz_gap_da": 0.05,
        "mz_match_tol_da": 0.01,
        "pseudocount": 1.0,
    }
    config_path = base_dir / "msi_config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    return {
        "base_dir": base_dir,
        "config_path": config_path,
        "region_labels": REGION_LABELS,
        "n_pixels_per_region": N_PIXELS_PER_REGION,
        "n_peaks": n_peaks,
        "nominal_mz": NOMINAL_MZ,
    }


@pytest.fixture(scope="session")
def script_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "script"
