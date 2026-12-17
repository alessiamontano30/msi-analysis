"""
Commands that read a table written by an earlier command (heatmaps, characterizing analytes,
ROC) must find it under --basedir/--outdir, wherever the command is launched from. Before the
fix, `heatmap` & co. looked for pca_output/tables/... relative to the current working
directory: run from elsewhere they crashed, or silently read another sample's tables.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from msi_stats.analysis import resolve_input_table


def test_resolve_input_table_defaults_to_outdir_tables(tmp_path):
    base, out = tmp_path / "data", tmp_path / "data" / "my_out"
    assert resolve_input_table(None, "x.csv", base, out) == out / "tables" / "x.csv"


def test_resolve_input_table_relative_is_against_basedir(tmp_path):
    base, out = tmp_path / "data", tmp_path / "out"
    assert resolve_input_table("sub/x.csv", "ignored.csv", base, out) == base / "sub" / "x.csv"


def test_resolve_input_table_absolute_is_kept(tmp_path):
    absolute = tmp_path / "elsewhere" / "x.csv"
    assert resolve_input_table(str(absolute), "ignored.csv", tmp_path, tmp_path) == absolute


def run_from(cwd: Path, command: str, args: list[str]) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "msi_stats.cli", command] + args
    return subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)


def test_heatmap_finds_pca_tables_without_explicit_paths(tmp_path, synthetic_dataset):
    """Relative, non-default --outdir; launched from an unrelated folder; no --top-loadings."""
    elsewhere = tmp_path / "unrelated_cwd"
    elsewhere.mkdir()
    common = [
        "--basedir", str(synthetic_dataset["base_dir"]),
        "--config", str(synthetic_dataset["config_path"]),
        "--outdir", "custom_out",
    ]
    outdir = Path(synthetic_dataset["base_dir"]) / "custom_out"

    for command in ["analyze", "heatmap", "heatmap-replicates-clustered"]:
        result = run_from(elsewhere, command, common)
        assert result.returncode == 0, f"{command} failed:\n{result.stdout}\n{result.stderr}"

    assert (outdir / "figures" / "heatmap_all_mz.svg").exists()
    assert not (elsewhere / "custom_out").exists()


def test_top_level_help_describes_every_command():
    from msi_stats.cli import COMMANDS

    result = subprocess.run([sys.executable, "-m", "msi_stats.cli", "--help"],
                            capture_output=True, text=True)
    assert result.returncode == 0
    lines = {line.split()[0]: line for line in result.stdout.splitlines()
             if line.startswith("  ") and line.split()}
    for name in COMMANDS:
        assert name in lines, name
        assert len(lines[name].split()) > 1, f"{name} has no description"
