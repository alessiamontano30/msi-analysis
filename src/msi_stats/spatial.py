"""
Spatial analysis of the pixels of each tissue section: ion maps, spatial autocorrelation
(Moran's I), unsupervised segmentation and lipid class maps, at two levels like the rest of
msi-stats: within each section (descriptive) and between experimental groups with one
observation per tissue (inferential).

Input
   - imzML files (+ .ibd), e.g. exported from SCiLS Lab one per tissue section ("Export to
     imzML" of each region, with the same feature list as the average file). They carry the x,y
     position of every pixel, which the SCiLS CSV exports do not. The section name is the file
     name up to the first '-' ("IR_6-Total Ion Count.imzML" -> IR_6), matched to the region
     names of the config, whose groups are used as in `sample-level`. Found automatically in
     the data folder and its sub-folders, or listed in the config as "imzml_files".
     When a file's m/z axis is the feature list of the average file (same number of values,
     each within its interval) the values are used as they are; otherwise the intensities
     inside each interval of the average file (m/z +/- "Interval Width") are summed and a
     warning says so: such a section was exported with another feature list and may not be
     comparable with the others: it is left out of the analysis unless --include-binned is given;
     re-export it with the same feature list.
   - or the MetaboAnalyst spatial format (--ma-intensity, --ma-meta): Spot_ID x m/z table and
     Spot_ID, x, y, ROI (optionally a Section column for several sections).
   Intensities are used as exported (SCiLS exports are already normalized, e.g. to the TIC);
   --normalize tic re-normalizes each pixel to its total over the features.

1. Spatial autocorrelation (Moran's I), per section (descriptive)
   For each m/z, Moran's I of log2(intensity + pseudocount) over the pixel grid, with the 8
   nearest pixels as neighbours (row-standardized). I near 0: the signal is scattered at random;
   I towards 1: it forms coherent areas (a structure of the tissue, or a gradient of the matrix
   or of the acquisition, which the maps help to tell apart). p-values (one-sided, positive
   autocorrelation, normal approximation) are BH-corrected within each section. With tens of
   thousands of pixels almost every m/z is "significant": read the value of I (MetaboAnalyst
   keeps I >= 0.2) rather than the p-value.

2. Spatial heterogeneity between groups (inferential, one observation per tissue)
   Moran's I of each m/z in each tissue, compared between groups (ANOVA, t-test with 2 groups,
   BH FDR, eta²): is an analyte more spatially organized in one group? Groups with fewer than 2
   tissues are left out of the comparison (it needs at least 2 such groups); sections should
   have the same pixel size.

3. Ion maps
   The m/z given with --mz or --mz-table (e.g. the characterizing analytes of `sample-level`),
   otherwise those with the highest median Moran's I; one row per section (ordered by group),
   one column per m/z, with the same color scale for all sections (0 to the 99th percentile of
   the pooled pixels), so that the sections can be compared by eye.

4. Segmentation (unsupervised)
   k-means (--k clusters) on the first principal components of all pixels of all sections
   together (log2, each m/z standardized over all pixels), so that cluster 1 means the same
   chemistry in every section. Outputs the cluster maps, the m/z that characterize each cluster
   (mean z-score), the share of each cluster in each tissue (descriptive) and its comparison
   between groups, one observation per tissue (inferential). A cluster found in one section
   only often reflects a batch or acquisition difference rather than biology.

5. Lipid class maps (with --lipid-classes)
   The m/z are annotated as in `msi-stats lipids` (polarity and ppm from the config or the
   options); the share of the annotated lipid signal carried by each main class is mapped per
   pixel. Annotations are putative.

6. Export to MetaboAnalyst (with --export-metaboanalyst)
   <section>_intensity.csv and <section>_meta.csv per section (x, y in micrometres if the
   pixel size is known), for its Spatial modules.

Usage:
    msi-stats spatial --config msi_config.json
    msi-stats spatial --mz 760.585 782.567 --k 6 --lipid-classes --export-metaboanalyst
    msi-stats spatial --ma-intensity brain_intensity.csv --ma-meta brain_meta.csv
"""

from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from scipy import sparse, stats
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from statsmodels.stats.multitest import multipletests

from .analysis import PSEUDOCOUNT, load_average_file, load_run_config, region_palette

# ----------------------------------------------------------------------------
# imzML reading (uncompressed, continuous or processed)
# ----------------------------------------------------------------------------

_DTYPES = {"32-bit float": "<f4", "64-bit float": "<f8", "32-bit integer": "<i4",
           "64-bit integer": "<i8", "16-bit float": "<f2"}


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


@dataclass
class Section:
    name: str
    x: np.ndarray                 # pixel column index (0-based)
    y: np.ndarray                 # pixel row index (0-based)
    values: np.ndarray            # pixels x features
    mz: np.ndarray                # feature m/z
    group: str = ""
    pixel_um: float | None = None
    source: str = ""
    mode: str = "direct"          # direct | binned
    roi: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)
    coords: np.ndarray | None = None  # original coordinates for the neighbours (default: x, y)

    def xy(self) -> np.ndarray:
        return self.coords if self.coords is not None else np.column_stack([self.x, self.y]).astype(float)


def read_imzml(path: Path) -> dict:
    """Pixel positions and m/z / intensity arrays of an imzML file (spectra read lazily from
    the .ibd). Returns dict(x, y, mz=list of arrays, intensity=list of arrays, pixel_um)."""
    path = Path(path)
    ibd_path = path.with_suffix(".ibd")
    if not ibd_path.exists():
        cand = [p for p in path.parent.glob(path.stem + ".*") if p.suffix.lower() == ".ibd"]
        if not cand:
            raise FileNotFoundError(f"{ibd_path} not found (an imzML needs its .ibd file)")
        ibd_path = cand[0]
    groups: dict[str, dict] = {}
    xs, ys, arrays = [], [], []
    pixel_um = None
    cur_group = None
    for event, el in ET.iterparse(path, events=("start", "end")):
        tag = _local(el.tag)
        if event == "start":
            if tag == "referenceableParamGroup":
                cur_group = el.get("id")
                groups[cur_group] = {}
            continue
        if tag == "referenceableParamGroup":
            for p in el:
                if _local(p.tag) == "cvParam":
                    groups[cur_group][p.get("name")] = p.get("value")
            cur_group = None
        elif tag == "cvParam" and el.get("name") == "pixel size x" and pixel_um is None:
            try:
                pixel_um = float(el.get("value"))
            except (TypeError, ValueError):
                pass
        elif tag == "spectrum":
            pos, arrs = {}, []
            for sub in el.iter():
                st = _local(sub.tag)
                if st == "cvParam" and sub.get("name") in ("position x", "position y"):
                    pos[sub.get("name")] = int(sub.get("value"))
                elif st == "binaryDataArray":
                    params = {}
                    for q in sub:
                        qt = _local(q.tag)
                        if qt == "referenceableParamGroupRef":
                            params.update(groups.get(q.get("ref"), {}))
                        elif qt == "cvParam":
                            params[q.get("name")] = q.get("value")
                    arrs.append(params)
            mz_p = next(a for a in arrs if "m/z array" in a)
            in_p = next(a for a in arrs if "intensity array" in a)
            for a in (mz_p, in_p):
                if "no compression" not in a:
                    raise ValueError(f"{path.name}: only uncompressed imzML is supported")
            xs.append(pos["position x"])
            ys.append(pos["position y"])
            arrays.append(tuple(
                (int(a["external offset"]), int(a["external array length"]),
                 next(v for k, v in _DTYPES.items() if k in a))
                for a in (mz_p, in_p)))
            el.clear()
    raw = np.memmap(ibd_path, dtype=np.uint8, mode="r")

    def get(off, n, dt):
        return np.frombuffer(raw, dtype=dt, count=n, offset=off)

    mz_cache: dict[int, np.ndarray] = {}
    mzs, ints = [], []
    for (mo, mn, md), (io, inn, idt) in arrays:
        if mo not in mz_cache:
            mz_cache[mo] = np.asarray(get(mo, mn, md), dtype=float)
        mzs.append(mz_cache[mo])
        ints.append(np.asarray(get(io, inn, idt), dtype=float))
    return {"x": np.array(xs), "y": np.array(ys), "mz": mzs, "intensity": ints, "pixel_um": pixel_um}


def to_feature_matrix(mzs: list[np.ndarray], ints: list[np.ndarray], feat_mz: np.ndarray,
                      feat_width: np.ndarray) -> tuple[np.ndarray, str]:
    """pixels x features. 'direct' when every spectrum's m/z axis is the feature list (same
    length, each value inside its interval); otherwise 'binned': intensities summed inside each
    interval feat_mz +/- feat_width."""
    n_f = len(feat_mz)
    direct = all(len(m) == n_f for m in mzs) and all(
        np.all(np.abs(m - feat_mz) <= feat_width) for m in {id(m): m for m in mzs}.values())
    if direct:
        return np.vstack(ints), "direct"
    order = np.argsort(feat_mz)
    lo = (feat_mz - feat_width)[order]
    hi = (feat_mz + feat_width)[order]
    X = np.zeros((len(ints), n_f))
    for i, (m, v) in enumerate(zip(mzs, ints)):
        j = np.searchsorted(lo, m, side="right") - 1
        ok = (j >= 0) & (m <= hi[np.clip(j, 0, None)])
        np.add.at(X[i], order[j[ok]], v[ok])
    return X, "binned"


def section_name(path: Path) -> str:
    return path.stem.split("-")[0].strip()


def find_imzml(base_dir: Path, cfg_files: dict | None) -> dict[str, Path]:
    if cfg_files:
        return {name: (base_dir / f if not Path(f).is_absolute() else Path(f)) for name, f in cfg_files.items()}
    files = sorted(p for p in base_dir.rglob("*") if p.suffix.lower() == ".imzml")
    return {section_name(p): p for p in files}


def match_region_name(name: str, regions: list[str]) -> str:
    """IR_6 / ir_6 -> the config's region name, case-insensitive."""
    low = {r.lower(): r for r in regions}
    return low.get(name.lower(), name.upper() if name.lower() == name else name)


def grid_from_coords(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Coordinates in any unit -> 0-based pixel indices and the pixel step. The step of each
    axis is the median distance, along that axis, to the nearest pixels lying mainly in its
    direction (works also when the grid is slightly rotated or not square)."""
    xy = np.column_stack([x, y]).astype(float)
    if len(xy) < 2:
        return np.zeros(len(xy), int), np.zeros(len(xy), int), 1.0
    _, idx = cKDTree(xy).query(xy, k=min(5, len(xy)))
    d = xy[idx[:, 1:]] - xy[:, None, :]
    dx, dy = np.abs(d[..., 0]).ravel(), np.abs(d[..., 1]).ravel()
    sx = np.median(dx[dx > dy]) if (dx > dy).any() else np.median(dy[dy > 0])
    sy = np.median(dy[dy >= dx]) if ((dy >= dx) & (dy > 0)).any() else sx
    xi = np.round((x - x.min()) / sx).astype(int)
    yi = np.round((y - y.min()) / sy).astype(int)
    return xi, yi, float(np.sqrt(sx * sy))


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------

def knn_weights(xy: np.ndarray, k: int = 8) -> sparse.csr_matrix:
    xy = np.asarray(xy, dtype=float)
    k = min(k, len(xy) - 1)
    _, idx = cKDTree(xy).query(xy, k=k + 1)
    nbr = idx[:, 1:]
    rows = np.repeat(np.arange(len(xy)), k)
    return sparse.csr_matrix((np.full(rows.size, 1.0 / k), (rows, nbr.ravel())), shape=(len(xy), len(xy)))


def morans_i(values: np.ndarray, W: sparse.csr_matrix) -> pd.DataFrame:
    """Moran's I of each column of values (pixels x features) with row-standardized weights W;
    z-score and one-sided p-value (positive autocorrelation) under the normality assumption."""
    n = values.shape[0]
    Z = values - values.mean(axis=0)
    denom = (Z ** 2).sum(axis=0)
    lag = W @ Z
    with np.errstate(invalid="ignore", divide="ignore"):
        I = (Z * lag).sum(axis=0) / denom
    s0 = W.sum()
    Ws = W + W.T
    s1 = 0.5 * Ws.multiply(Ws).sum()
    s2 = float(((np.asarray(W.sum(axis=1)).ravel() + np.asarray(W.sum(axis=0)).ravel()) ** 2).sum())
    I = I * n / s0
    e = -1.0 / (n - 1)
    var = (n * n * s1 - n * s2 + 3 * s0 * s0) / ((n * n - 1) * s0 * s0) - e * e
    z = (I - e) / np.sqrt(var)
    p = stats.norm.sf(z)
    p = np.where(denom > 0, p, np.nan)
    return pd.DataFrame({"morans_i": np.where(denom > 0, I, np.nan), "z": z, "p_value": p})


def group_tests(values: pd.DataFrame, labels: pd.Series, family: str, alpha: float,
                row_name: str = "feature") -> pd.DataFrame:
    from .lipids import group_tests as _gt  # same tests as the lipid class profiles
    out = _gt(values, labels, family, alpha)
    return out.rename(columns={"class": row_name}) if not out.empty else out


def log_values(X: np.ndarray, pseudocount: float) -> np.ndarray:
    return np.log2(np.clip(X, 0, None) + pseudocount)


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def _image(sec: Section, v: np.ndarray, fill=np.nan) -> np.ndarray:
    img = np.full((sec.y.max() + 1, sec.x.max() + 1), fill, dtype=float)
    img[sec.y, sec.x] = v
    return img


def _save(fig, outdir: Path, name: str):
    fig.savefig(outdir / "figures" / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _panel_size(sections: list[Section]) -> tuple[float, float]:
    w = max(s.x.max() + 1 for s in sections)
    h = max(s.y.max() + 1 for s in sections)
    scale = 2.2 / max(w, h)
    return max(w * scale, 1.2), max(h * scale, 1.2)


def plot_feature_maps(sections: list[Section], data: dict[str, np.ndarray], features: list[int],
                      labels: list[str], outdir: Path, stem: str, per_page: int = 6, cmap="viridis",
                      pooled_scale: bool = True, unit: str = "intensity"):
    pw, ph = _panel_size(sections)
    names = []
    for page, start in enumerate(range(0, len(features), per_page), 1):
        feats = features[start:start + per_page]
        fig, axes = plt.subplots(len(sections), len(feats), squeeze=False,
                                 figsize=(pw * len(feats) + 1.2, ph * len(sections) + 0.8))
        for c, f in enumerate(feats):
            pooled = np.concatenate([data[s.name][:, f] for s in sections])
            pooled = pooled[np.isfinite(pooled)]
            vmax = np.percentile(pooled, 99) if pooled.size else 1.0
            vmin = 0.0 if pooled.size and pooled.min() >= 0 else (np.percentile(pooled, 1) if pooled.size else 0)
            for r, sec in enumerate(sections):
                ax = axes[r, c]
                im = ax.imshow(_image(sec, data[sec.name][:, f]), cmap=cmap, vmin=vmin,
                               vmax=vmax if vmax > vmin else vmin + 1, interpolation="nearest")
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if r == 0:
                    ax.set_title(labels[f], fontsize=9)
                if c == 0:
                    ax.set_ylabel(f"{sec.name}\n({sec.group})" if sec.group else sec.name, fontsize=8)
            cb = fig.colorbar(im, ax=axes[:, c], location="bottom", fraction=0.025, pad=0.01, aspect=12)
            cb.ax.tick_params(labelsize=6)
            cb.set_label(unit, fontsize=6)
        name = f"{stem}_{page:02d}.svg"
        _save(fig, outdir, name)
        names.append(name)
    return names


def plot_cluster_maps(sections: list[Section], clusters: dict[str, np.ndarray], k: int, outdir: Path):
    colors = region_palette(k)
    cmap = ListedColormap(colors)
    pw, ph = _panel_size(sections)
    ncol = min(len(sections), 5)
    nrow = int(np.ceil(len(sections) / ncol))
    fig, axes = plt.subplots(nrow, ncol, squeeze=False, figsize=(pw * ncol + 1.5, ph * nrow + 0.8))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, sec in zip(axes.ravel(), sections):
        ax.imshow(_image(sec, clusters[sec.name].astype(float)), cmap=cmap, vmin=-0.5, vmax=k - 0.5,
                  interpolation="nearest")
        ax.set_title(f"{sec.name} ({sec.group})" if sec.group else sec.name, fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[i]) for i in range(k)]
    fig.legend(handles, [f"cluster {i + 1}" for i in range(k)], loc="center left",
               bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=8)
    fig.suptitle("Spatial segmentation (k-means on all sections together)", fontsize=10)
    _save(fig, outdir, "spatial_clusters_maps.svg")


def plot_cluster_share(share: pd.DataFrame, groups: pd.Series, outdir: Path):
    k = share.shape[0]
    colors = region_palette(k)
    cols = list(groups.sort_values(kind="stable").index)
    fig, ax = plt.subplots(figsize=(max(4, 0.6 * len(cols) + 2), 4))
    bottom = np.zeros(len(cols))
    for i, cl in enumerate(share.index):
        v = share.loc[cl, cols].to_numpy()
        ax.bar(cols, v, bottom=bottom, color=colors[i], label=cl)
        bottom += v
    ax.set_ylabel("Share of the section's pixels (%)")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=45)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    ax.legend(frameon=False, bbox_to_anchor=(1.0, 1.0), loc="upper left", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Cluster share per section (descriptive)", fontsize=10)
    _save(fig, outdir, "spatial_cluster_share_per_section.svg")


def plot_morans_distribution(mi: pd.DataFrame, sections: list[Section], outdir: Path, threshold: float):
    names = [s.name for s in sections]
    groups = [s.group for s in sections]
    gpal = dict(zip(dict.fromkeys(groups), region_palette(len(set(groups)))))
    fig, ax = plt.subplots(figsize=(max(4, 0.7 * len(names) + 2), 4))
    data = [mi[n].dropna().to_numpy() for n in names]
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False)
    for patch, g in zip(bp["boxes"], groups):
        patch.set_facecolor(gpal[g]); patch.set_alpha(0.6)
    rng = np.random.default_rng(0)
    for i, d in enumerate(data, 1):
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=6, color="k", alpha=0.5, rasterized=True)
    ax.axhline(threshold, ls="--", color="grey", lw=1)
    ax.set_xticks(range(1, len(names) + 1), names, rotation=45, ha="right")
    ax.set_ylabel("Moran's I (one dot per m/z)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Spatial autocorrelation per section (descriptive)", fontsize=10)
    _save(fig, outdir, "spatial_morans_i_per_section.svg")


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------

def load_sections_imzml(base_dir: Path, cfg: dict, feat_mz: np.ndarray, feat_width: np.ndarray) -> list[Section]:
    from .sample_level import default_group
    files = find_imzml(base_dir, cfg.get("imzml_files"))
    if not files:
        raise SystemExit(f"No imzML files found in {base_dir} (or set \"imzml_files\" in the config)")
    regions = list((cfg.get("region_files") or {}).keys())
    group_of = cfg.get("groups") or {}
    sections = []
    for raw_name, path in files.items():
        name = match_region_name(raw_name, regions) if regions else raw_name
        d = read_imzml(path)
        X, mode = to_feature_matrix(d["mz"], d["intensity"], feat_mz, feat_width)
        sec = Section(name=name, x=d["x"] - d["x"].min(), y=d["y"] - d["y"].min(), values=X, mz=feat_mz,
                      group=group_of.get(name, default_group(name)), pixel_um=d["pixel_um"], source=path.name,
                      mode=mode)
        if mode == "binned":
            n_axis = len(d["mz"][0])
            sec.notes.append(f"{name}: its m/z axis ({n_axis} values) is not the feature list of the average "
                             f"file ({len(feat_mz)} peaks): intensities summed inside each peak interval. It was "
                             "probably exported with another feature list, so it may not be comparable with the "
                             "other sections: left out (--include-binned to keep it); re-export it with "
                             "the same feature list.")
        sections.append(sec)
    return sections


def load_sections_metaboanalyst(intensity_path: Path, meta_path: Path) -> list[Section]:
    I = pd.read_csv(intensity_path, index_col=0)
    M = pd.read_csv(meta_path, index_col=0).reindex(I.index)
    if M[["x", "y"]].isna().any().any():
        raise SystemExit("Some Spot_ID of the intensity table are missing from the meta table")
    mz = np.array([float(re.sub(r"[^0-9.]", "", str(c)) or "nan") for c in I.columns])
    sec_col = next((c for c in M.columns if c.lower() in ("section", "sample", "slide")), None)
    groups_col = next((c for c in M.columns if c.lower() == "group"), None)
    parts = M.groupby(sec_col, sort=False) if sec_col else [(Path(intensity_path).stem.replace("_intensity", ""), M)]
    sections = []
    for name, m in parts:
        xi, yi, step = grid_from_coords(m["x"].to_numpy(float), m["y"].to_numpy(float))
        sections.append(Section(name=str(name), x=xi, y=yi, values=I.loc[m.index].to_numpy(float), mz=mz,
                                group=str(m[groups_col].iloc[0]) if groups_col else "",
                                pixel_um=step, source=Path(intensity_path).name,
                                coords=m[["x", "y"]].to_numpy(float),
                                roi=m["ROI"].astype(str).to_numpy() if "ROI" in m else None))
    return sections


def export_metaboanalyst(sections: list[Section], outdir: Path):
    d = outdir / "metaboanalyst"
    d.mkdir(parents=True, exist_ok=True)
    for s in sections:
        ids = [f"{s.name}_px_{x}_{y}" for x, y in zip(s.x, s.y)]
        step = s.pixel_um or 1.0
        cols = [f"{m:.4f}" for m in s.mz]
        pd.DataFrame(s.values, index=pd.Index(ids, name="Spot_ID"), columns=cols).to_csv(
            d / f"{s.name}_intensity.csv", float_format="%.5g")
        roi = s.roi if s.roi is not None else np.full(len(ids), s.name)
        pd.DataFrame({"x": (s.x + 1) * step, "y": (s.y + 1) * step, "ROI": roi},
                     index=pd.Index(ids, name="Spot_ID")).to_csv(d / f"{s.name}_meta.csv")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--basedir", type=str, default=".")
    parser.add_argument("--outdir", type=str, default="spatial_output")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--ma-intensity", type=str, default=None, help="MetaboAnalyst *_intensity.csv")
    parser.add_argument("--ma-meta", type=str, default=None, help="MetaboAnalyst *_meta.csv")
    parser.add_argument("--normalize", choices=["none", "tic"], default="none",
                        help="Pixel normalization (default none: SCiLS exports are already normalized)")
    parser.add_argument("--neighbors", type=int, default=8, help="Nearest pixels used by Moran's I (default 8)")
    parser.add_argument("--moran-threshold", type=float, default=0.2,
                        help="Moran's I above which an m/z is called spatially structured (default 0.2)")
    parser.add_argument("--mz", type=float, nargs="+", default=None, help="m/z to map")
    parser.add_argument("--mz-table", type=str, default=None,
                        help="Table with an 'mz' column whose m/z are mapped (e.g. characterizing analytes)")
    parser.add_argument("--n-maps", type=int, default=12, help="m/z mapped when none are given (default 12)")
    parser.add_argument("--k", type=int, default=5, help="Number of clusters of the segmentation (default 5)")
    parser.add_argument("--skip-segmentation", action="store_true")
    parser.add_argument("--lipid-classes", action="store_true", help="Map the lipid class shares")
    parser.add_argument("--polarity", choices=["positive", "negative"], default=None)
    parser.add_argument("--ppm", type=float, default=None)
    parser.add_argument("--include-binned", action="store_true",
                        help="Keep the sections whose imzML has another feature list (values summed per "
                             "peak interval; may not be comparable)")
    parser.add_argument("--export-metaboanalyst", action="store_true")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    base_dir = Path(args.basedir).resolve()
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = base_dir / outdir
    (outdir / "tables").mkdir(parents=True, exist_ok=True)
    (outdir / "figures").mkdir(parents=True, exist_ok=True)

    print("1) Reading the sections...")
    if args.ma_intensity or args.ma_meta:
        if not (args.ma_intensity and args.ma_meta):
            raise SystemExit("--ma-intensity and --ma-meta go together")
        cfg = {"pseudocount": PSEUDOCOUNT, "polarity": None, "ppm": None}
        sections = load_sections_metaboanalyst(Path(args.ma_intensity), Path(args.ma_meta))
        avg_width = None
    else:
        cfg = load_run_config(args.config, base_dir)
        avg = load_average_file(base_dir / cfg["average_file"])
        feat_mz = avg["mz"].to_numpy(float)
        avg_width = avg["width_da"].to_numpy(float) if "width_da" in avg else None
        if avg_width is None or not np.isfinite(avg_width).all():
            avg_width = np.full(len(feat_mz), cfg.get("mz_match_tol_da", 0.01))
        sections = load_sections_imzml(base_dir, cfg, feat_mz, avg_width)
    all_sections = list(sections)
    if not args.include_binned:
        sections = [s for s in sections if s.mode != "binned"]
        if not sections:
            raise SystemExit("No section has the feature list of the average file: re-export the imzML files "
                             "with it, or use --include-binned")
    group_rank = {g: i for i, g in enumerate(dict.fromkeys(sorted(s.group for s in sections)))}
    sections.sort(key=lambda s: (group_rank[s.group], s.name))
    mz = sections[0].mz
    labels = [f"{m:.3f}" for m in mz]
    pc = float(cfg.get("pseudocount", PSEUDOCOUNT))
    for s in all_sections:
        if args.normalize == "tic":
            tot = s.values.sum(axis=1, keepdims=True)
            s.values = np.divide(s.values, tot, out=np.zeros_like(s.values), where=tot > 0) * np.median(tot)
        print(f"   {s.name:12s} group {s.group or '-':8s} {len(s.x):7d} pixels  "
              f"{s.x.max() + 1}x{s.y.max() + 1} grid  ({s.mode}{'' if s in sections else ', left out'})")
        for n in s.notes:
            print("   WARNING: " + n)
    pd.DataFrame([{"section": s.name, "group": s.group, "file": s.source, "n_pixels": len(s.x),
                   "width_px": s.x.max() + 1, "height_px": s.y.max() + 1, "pixel_size": s.pixel_um,
                   "values": s.mode, "used": s in sections} for s in all_sections]).to_csv(outdir / "tables" / "spatial_sections.csv", index=False)
    logv = {s.name: log_values(s.values, pc) for s in sections}

    print(f"2) Moran's I per m/z and section ({args.neighbors} nearest pixels)...")
    mi = pd.DataFrame(index=mz)
    long = []
    for s in sections:
        res = morans_i(logv[s.name], knn_weights(s.xy(), args.neighbors))
        ok = res["p_value"].notna()
        res["q_value"] = np.nan
        res.loc[ok, "q_value"] = multipletests(res.loc[ok, "p_value"], method="fdr_bh")[1]
        res.insert(0, "mz", mz)
        res.insert(0, "section", s.name)
        res.insert(1, "group", s.group)
        long.append(res)
        mi[s.name] = res["morans_i"].to_numpy()
    long = pd.concat(long, ignore_index=True)
    long.to_csv(outdir / "tables" / "spatial_morans_i_per_section.csv", index=False)
    summary = pd.DataFrame({"mz": mz, "median_morans_i": mi.median(axis=1).to_numpy(),
                            "min_morans_i": mi.min(axis=1).to_numpy(), "max_morans_i": mi.max(axis=1).to_numpy(),
                            "n_sections_structured": (mi >= args.moran_threshold).sum(axis=1).to_numpy(),
                            "n_sections": mi.shape[1]})
    summary = summary.sort_values("median_morans_i", ascending=False).reset_index(drop=True)
    summary.to_csv(outdir / "tables" / "spatial_morans_i_summary.csv", index=False)
    n_struct = int((summary["median_morans_i"] >= args.moran_threshold).sum())
    print(f"   {n_struct} of {len(mz)} m/z with median Moran's I >= {args.moran_threshold:g}")
    plot_morans_distribution(mi, sections, outdir, args.moran_threshold)

    groups_all = pd.Series({s.name: s.group for s in sections})
    counts = groups_all.value_counts()
    small = [g for g, n in counts.items() if n < 2]
    groups = groups_all[~groups_all.isin(small)]
    can_compare = groups.nunique() >= 2
    found = ", ".join(f"{g or '-'} n={n}" for g, n in counts.items())
    why_not = f"needs at least 2 groups with at least 2 sections each (found: {found})"
    left_out = (f" (left out, fewer than 2 sections: {', '.join(small)})" if small and can_compare else "")
    print("3) Spatial heterogeneity between groups (one observation per tissue)...")
    if can_compare:
        mi_l = mi[list(groups.index)].copy()
        mi_l.index = labels
        print(f"   groups: " + ", ".join(f"{g} n={n}" for g, n in groups.value_counts().items()) + left_out)
        gt = group_tests(mi_l, groups, "Moran's I", args.alpha, row_name="mz")
        if not gt.empty:
            gt["mz"] = gt["mz"].astype(float)
            gt.to_csv(outdir / "tables" / "spatial_morans_i_group_tests.csv", index=False)
            print(f"   {len(gt)} tests, {int(gt['significant'].sum())} with q < {args.alpha:g}")
        pixel_sizes = {s.pixel_um for s in sections}
        if len(pixel_sizes) > 1:
            print(f"   WARNING: the sections have different pixel sizes ({sorted(map(str, pixel_sizes))}): "
                  "Moran's I depends on it, compare with care.")
    else:
        print("   skipped: " + why_not)

    print("4) Ion maps...")
    if args.mz or args.mz_table:
        wanted = list(args.mz or [])
        if args.mz_table:
            p = Path(args.mz_table)
            p = p if p.is_absolute() else base_dir / p
            if p.exists():
                t = pd.read_csv(p)
                if "mz" in t.columns:
                    wanted += t["mz"].astype(float).tolist()[: args.n_maps]
            else:
                print(f"   (table not found: {p})")
        feats = []
        for w in wanted:
            j = int(np.argmin(np.abs(mz - w)))
            if abs(mz[j] - w) <= max(0.05, 3 * (avg_width[j] if avg_width is not None else 0)) and j not in feats:
                feats.append(j)
            elif j not in feats:
                print(f"   (m/z {w} not among the features, skipped)")
        why = "requested"
    else:
        feats = []
    if not feats:
        if args.mz or args.mz_table:
            print("   none of the requested m/z found: mapping the most spatially structured ones")
        feats = [int(np.argmin(np.abs(mz - m))) for m in summary["mz"].head(args.n_maps)]
        why = "highest median Moran's I"
    if feats:
        data = {s.name: s.values for s in sections}
        names = plot_feature_maps(sections, data, feats, labels, outdir, "spatial_ion_maps")
        print(f"   {len(feats)} m/z ({why}): {', '.join(names)}")

    if not args.skip_segmentation:
        print(f"5) Segmentation: k-means with k={args.k} on all pixels of all sections...")
        allv = np.vstack([logv[s.name] for s in sections])
        sd = allv.std(axis=0)
        keep = sd > 0
        Zall = (allv[:, keep] - allv[:, keep].mean(axis=0)) / sd[keep]
        rng = np.random.default_rng(args.seed)
        fit_idx = rng.choice(len(Zall), size=min(len(Zall), 60000), replace=False)
        n_pc = int(min(10, Zall.shape[1], len(fit_idx) - 1))
        pca = PCA(n_components=n_pc, random_state=args.seed).fit(Zall[fit_idx])
        scores = pca.transform(Zall)
        km = KMeans(n_clusters=args.k, n_init=4, random_state=args.seed).fit(scores[fit_idx])
        lab = km.predict(scores)
        order = np.argsort(-np.bincount(lab, minlength=args.k))   # cluster 1 = the largest
        relabel = np.empty(args.k, dtype=int)
        relabel[order] = np.arange(args.k)
        lab = relabel[lab]
        clusters, start = {}, 0
        for s in sections:
            clusters[s.name] = lab[start:start + len(s.x)]
            start += len(s.x)
        names_k = [f"cluster {i + 1}" for i in range(args.k)]
        share = pd.DataFrame({s.name: np.bincount(clusters[s.name], minlength=args.k) / len(s.x) * 100
                              for s in sections}, index=names_k)
        share.index.name = "cluster"
        share.to_csv(outdir / "tables" / "spatial_cluster_share_per_section.csv")
        prof = pd.DataFrame(Zall).groupby(lab).mean()
        prof.index = names_k
        prof.columns = [labels[i] for i in np.where(keep)[0]]
        prof.T.rename_axis("mz").to_csv(outdir / "tables" / "spatial_cluster_profiles_zscore.csv")
        top = []
        for cl in names_k:
            r = prof.loc[cl].sort_values(ascending=False)
            top.append({"cluster": cl, "n_pixels": int((lab == names_k.index(cl)).sum()),
                        "n_sections_over_5pct": int((share.loc[cl] >= 5).sum()),
                        "top_mz_up": "; ".join(f"{m} ({v:+.2f})" for m, v in r.head(5).items()),
                        "top_mz_down": "; ".join(f"{m} ({v:+.2f})" for m, v in r.tail(5)[::-1].items())})
        pd.DataFrame(top).to_csv(outdir / "tables" / "spatial_cluster_summary.csv", index=False)
        lab_tab = pd.concat([pd.DataFrame({"section": s.name, "x": s.x, "y": s.y,
                                           "cluster": clusters[s.name] + 1}) for s in sections])
        lab_tab.to_csv(outdir / "tables" / "spatial_cluster_labels.csv.gz", index=False)
        plot_cluster_maps(sections, clusters, args.k, outdir)
        plot_cluster_share(share, groups_all, outdir)
        present = share >= 5
        for cl in names_k:
            where = list(present.columns[present.loc[cl]])
            if len(sections) > 2 and 0 < len(where) <= max(1, len(sections) // 3):
                print(f"   NOTE: {cl} covers >= 5% of {', '.join(where)} only: possibly a batch, "
                      "acquisition or export difference rather than a tissue structure; check the maps.")
        if can_compare:
            gt = group_tests(share[list(groups.index)], groups, "cluster share (%)", args.alpha,
                             row_name="cluster")
            if not gt.empty:
                gt.to_csv(outdir / "tables" / "spatial_cluster_group_tests.csv", index=False)
                print(f"   cluster share between groups: {int(gt['significant'].sum())} of {len(gt)} "
                      f"with q < {args.alpha:g}")

    if args.lipid_classes:
        from .lipids import annotate, build_library, resolve_polarity_ppm
        print("6) Lipid class maps...")
        polarity, ppm, notes = resolve_polarity_ppm(args.polarity, args.ppm, cfg)
        for n in notes:
            print("   NOTE: " + n)
        mean_int = np.vstack([s.values for s in sections]).mean(axis=0)
        annot, _ = annotate(mz, mean_int, build_library(polarity), ppm)
        used = annot["used_in_profiles"].to_numpy()
        annot.to_csv(outdir / "tables" / "spatial_lipid_annotation.csv", index=False)
        cls = annot.loc[used, "main_class"].to_numpy()
        uniq = list(pd.Series(cls).value_counts().index) if used.any() else []
        if len(uniq) < 2:
            print(f"   {int(used.sum())} annotated m/z, {len(uniq)} class(es): no class maps "
                  f"({polarity} mode, {ppm:g} ppm).")
        else:
            data = {}
            for s in sections:
                v = s.values[:, used]
                tot = v.sum(axis=1)
                sh = np.column_stack([v[:, cls == c].sum(axis=1) for c in uniq])
                data[s.name] = np.divide(sh, tot[:, None], out=np.full_like(sh, np.nan),
                                         where=tot[:, None] > 0) * 100
            n_show = min(len(uniq), 6)
            plot_feature_maps(sections, data, list(range(n_show)), uniq, outdir, "spatial_lipid_class_maps",
                              cmap="magma", unit="% of lipid signal")
            print(f"   {int(used.sum())} annotated m/z in {len(uniq)} main classes; maps of the {n_show} largest")

    if args.export_metaboanalyst:
        export_metaboanalyst(sections, outdir)
        print(f"   MetaboAnalyst files: {outdir / 'metaboanalyst'}")

    print(f"\nDone. Results in: {outdir}")


if __name__ == "__main__":
    main()
