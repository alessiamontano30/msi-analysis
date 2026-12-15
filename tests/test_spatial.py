"""
Tests for the spatial analysis (`msi-stats spatial`).

Synthetic imzML files (+ .ibd) are written with a known spatial pattern: in group B one m/z
forms a bright half of the section (strong spatial autocorrelation), in group A it is random
noise. One extra section is exported with another m/z axis and must be left out by default.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from msi_stats.spatial import (
    grid_from_coords,
    knn_weights,
    morans_i,
    read_imzml,
    to_feature_matrix,
)

FEAT_MZ = np.array([500.1, 600.2, 700.3, 800.4])
WIDTH = np.full(4, 0.05)
SIDE = 20


def write_imzml(path: Path, xs, ys, mz_axis: np.ndarray, intens: np.ndarray, pixel_um: int = 50):
    """Minimal continuous, uncompressed imzML: m/z axis stored once, intensities per pixel."""
    ibd = bytearray(16)  # uuid placeholder
    mz_off = len(ibd)
    ibd += mz_axis.astype("<f8").tobytes()
    spectra = []
    for i, (x, y) in enumerate(zip(xs, ys)):
        off = len(ibd)
        ibd += intens[i].astype("<f4").tobytes()
        spectra.append(f"""
      <spectrum id="s{i}" index="{i}">
        <scanList><scan>
          <cvParam name="position x" value="{x}"/><cvParam name="position y" value="{y}"/>
        </scan></scanList>
        <binaryDataArrayList>
          <binaryDataArray><referenceableParamGroupRef ref="mzArray"/>
            <cvParam name="external offset" value="{mz_off}"/>
            <cvParam name="external array length" value="{len(mz_axis)}"/></binaryDataArray>
          <binaryDataArray><referenceableParamGroupRef ref="intensities"/>
            <cvParam name="external offset" value="{off}"/>
            <cvParam name="external array length" value="{len(mz_axis)}"/></binaryDataArray>
        </binaryDataArrayList>
      </spectrum>""")
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml">
  <referenceableParamGroupList>
    <referenceableParamGroup id="mzArray"><cvParam name="m/z array"/><cvParam name="64-bit float"/>
      <cvParam name="no compression"/></referenceableParamGroup>
    <referenceableParamGroup id="intensities"><cvParam name="intensity array"/><cvParam name="32-bit float"/>
      <cvParam name="no compression"/></referenceableParamGroup>
  </referenceableParamGroupList>
  <scanSettingsList><scanSettings><cvParam name="pixel size x" value="{pixel_um}"/></scanSettings></scanSettingsList>
  <run><spectrumList>{''.join(spectra)}
  </spectrumList></run>
</mzML>"""
    path.write_text(xml, encoding="utf-8")
    path.with_suffix(".ibd").write_bytes(bytes(ibd))


def section_values(patterned: bool, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[1:SIDE + 1, 1:SIDE + 1]
    xs, ys = xx.ravel(), yy.ravel()
    X = rng.uniform(5, 6, size=(xs.size, len(FEAT_MZ)))
    if patterned:
        X[:, 1] = np.where(xs > SIDE / 2, 40.0, 5.0) + rng.normal(0, 1, xs.size)
    else:
        X[:, 1] = rng.uniform(5, 40, xs.size)
    return xs, ys, X


def write_spatial_dataset(base: Path) -> Path:
    rng = np.random.default_rng(1)
    sections = {"A_1": False, "A_2": False, "B_1": True, "B_2": True}
    (base / "imzml").mkdir()
    for name, patterned in sections.items():
        xs, ys, X = section_values(patterned, rng)
        write_imzml(base / "imzml" / f"{name}-Total Ion Count.imzML", xs, ys, FEAT_MZ + 0.01, X)
    # a section exported with another (finer) m/z axis
    xs, ys, X = section_values(True, rng)
    fine = np.sort(np.concatenate([FEAT_MZ - 0.02, FEAT_MZ + 0.02]))
    write_imzml(base / "imzml" / "B_3-Total Ion Count.imzML", xs, ys, fine, np.repeat(X, 2, axis=1) / 2)
    regions = list(sections) + ["B_3"]
    cols = [f"Average intensity (Peak Area) - {r} - Total Ion Count" for r in regions]
    lines = ["# synthetic average", "m/z;Interval Width (+/- Da);Color;Name;" + ";".join(cols)]
    for m in FEAT_MZ:
        lines.append(f"{m:.4f};0.05;#000000;;" + ";".join("10" for _ in regions))
    (base / "avg.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cfg = {"region_files": {r: f"{r}-Total Ion Count.csv" for r in regions}, "average_file": "avg.csv"}
    (base / "cfg.json").write_text(json.dumps(cfg), encoding="utf-8")
    return base / "cfg.json"


def test_read_imzml_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    xs, ys, X = section_values(True, rng)
    write_imzml(tmp_path / "s.imzML", xs, ys, FEAT_MZ, X)
    d = read_imzml(tmp_path / "s.imzML")
    assert list(d["x"]) == list(xs) and list(d["y"]) == list(ys)
    assert d["pixel_um"] == 50
    M, mode = to_feature_matrix(d["mz"], d["intensity"], FEAT_MZ, WIDTH)
    assert mode == "direct"
    assert np.allclose(M, X.astype("<f4"))


def test_other_mz_axis_is_binned():
    fine = np.array([500.08, 500.12, 600.2, 650.0])  # 650 falls in no interval
    M, mode = to_feature_matrix([fine], [np.array([1.0, 2.0, 3.0, 9.0])], FEAT_MZ, WIDTH)
    assert mode == "binned"
    assert np.allclose(M[0], [3.0, 3.0, 0.0, 0.0])


def _brute_force_moran(v, xy, k):
    from scipy.spatial import cKDTree
    _, idx = cKDTree(xy).query(xy, k=k + 1)
    z = v - v.mean()
    num = sum(z[i] * z[idx[i, 1:]].mean() for i in range(len(v)))
    return num / (z ** 2).sum()


def test_morans_i_values():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    xy = np.column_stack([xx.ravel(), yy.ravel()]).astype(float)
    gradient = xx.ravel().astype(float)
    noise = rng.normal(size=xy.shape[0])
    checker = ((xx + yy) % 2).ravel().astype(float)
    res = morans_i(np.column_stack([gradient, noise, checker]), knn_weights(xy, 4))
    i_grad, i_noise, i_check = res["morans_i"]
    assert i_grad > 0.8 and abs(i_noise) < 0.1 and i_check < -0.8
    assert res["p_value"].iloc[0] < 1e-6 and res["p_value"].iloc[2] > 0.99
    assert abs(i_grad - _brute_force_moran(gradient, xy, 4)) < 1e-9
    assert abs(res["morans_i"].iloc[1] - _brute_force_moran(noise, xy, 4)) < 1e-9


def test_grid_from_rotated_coordinates():
    yy, xx = np.mgrid[0:10, 0:12]
    a = np.deg2rad(1.0)
    x = 78 * (xx * np.cos(a) - yy * np.sin(a)) + 1000
    y = 65 * (xx * np.sin(a) + yy * np.cos(a)) + 500
    xi, yi, _ = grid_from_coords(x.ravel(), y.ravel())
    assert len(set(zip(xi, yi))) == x.size        # no two pixels on the same grid cell
    assert xi.max() + 1 <= 13 and yi.max() + 1 <= 11


def test_spatial_cli_end_to_end(tmp_path):
    config = write_spatial_dataset(tmp_path)
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-m", "msi_stats.cli", "spatial", "--basedir", str(tmp_path),
                        "--config", str(config), "--outdir", str(out), "--k", "3", "--export-metaboanalyst"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
    assert "B_3" in r.stdout and "left out" in r.stdout
    sec = pd.read_csv(out / "tables" / "spatial_sections.csv")
    assert dict(zip(sec["section"], sec["used"])) == {"A_1": True, "A_2": True, "B_1": True, "B_2": True,
                                                      "B_3": False}
    mi = pd.read_csv(out / "tables" / "spatial_morans_i_per_section.csv")
    m600 = mi[np.isclose(mi["mz"], 600.2)].set_index("section")["morans_i"]
    assert (m600[["B_1", "B_2"]] > 0.7).all() and (m600[["A_1", "A_2"]].abs() < 0.2).all()
    gt = pd.read_csv(out / "tables" / "spatial_morans_i_group_tests.csv")
    top = gt.iloc[0]
    assert np.isclose(top["mz"], 600.2) and top["mean_B"] > top["mean_A"]
    share = pd.read_csv(out / "tables" / "spatial_cluster_share_per_section.csv", index_col=0)
    assert np.allclose(share.sum(axis=0), 100)
    assert (out / "figures" / "spatial_clusters_maps.svg").exists()
    assert (out / "figures" / "spatial_ion_maps_01.svg").exists()
    meta = pd.read_csv(out / "metaboanalyst" / "B_1_meta.csv")
    assert list(meta.columns) == ["Spot_ID", "x", "y", "ROI"] and len(meta) == SIDE * SIDE
    assert not (out / "metaboanalyst" / "B_3_meta.csv").exists()


def test_spatial_cli_metaboanalyst_input(tmp_path):
    rng = np.random.default_rng(2)
    xs, ys, X = section_values(True, rng)
    ids = [f"px_{x}_{y}" for x, y in zip(xs, ys)]
    pd.DataFrame(X, index=pd.Index(ids, name="Spot_ID"), columns=[f"{m:.4f}" for m in FEAT_MZ]).to_csv(
        tmp_path / "t_intensity.csv")
    pd.DataFrame({"x": xs * 30, "y": ys * 30, "ROI": np.where(xs > SIDE / 2, "right", "left")},
                 index=pd.Index(ids, name="Spot_ID")).to_csv(tmp_path / "t_meta.csv")
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-m", "msi_stats.cli", "spatial", "--ma-intensity",
                        str(tmp_path / "t_intensity.csv"), "--ma-meta", str(tmp_path / "t_meta.csv"),
                        "--outdir", str(out), "--k", "2"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
    assert "skipped" in r.stdout  # one section: no group comparison
    summ = pd.read_csv(out / "tables" / "spatial_morans_i_summary.csv")
    assert np.isclose(summ.iloc[0]["mz"], 600.2)


def test_run_all_runs_spatial_part_when_imzml_present(tmp_path):
    config = write_spatial_dataset(tmp_path)
    (tmp_path / "msi_config.json").write_text(config.read_text(encoding="utf-8"), encoding="utf-8")
    results = tmp_path / "results"
    r = subprocess.run([sys.executable, "-m", "msi_stats.cli", "run-all", str(tmp_path), "--results-dir",
                        str(results), "--skip-pixel", "--skip-samples", "--skip-lipids", "--no-open"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
    assert (results / "4_spatial" / "tables" / "spatial_morans_i_summary.csv").exists()
    assert "4 spatial" in (results / "run_summary.txt").read_text(encoding="utf-8")
