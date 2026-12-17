# Changelog

All notable changes to `msi-stats` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

## [0.3.0] - 2026-12-17

### Added
- `msi-stats lipids`: putative lipid annotation by exact mass (MS1, LIPID MAPS sum-composition
  names such as `PC 34:1`, `SM 34:1;O2`) against a library generated from chemical formulas
  (34 classes: PC, PE, PS, PI, PG, PA and their lyso and ether forms; SM, Cer, HexCer,
  Hex2Cer and SHexCer, both ;O2 and hydroxylated ;O3; MG, DG, DG O-, TG, MGDG, CE, CAR, FA),
  with the adducts each class forms in MALDI in positive or negative mode, realistic limits on chain unsaturation, a default tolerance of
  20 ppm (suited to MALDI-TOF), candidates ranked by common ion, support from other ions of
  the same species and ppm error, every candidate listed grouped by class with its ppm error,
  and flags (several candidates or classes, uncommon ion, possible 13C isotope, several
  ions). Lipid class profiles (class share, intensity-weighted chain length and double bonds,
  share of species by number of double bonds) per region, descriptive, and per experimental
  group with one observation per tissue (ANOVA/t-test + FDR, eta²). Warnings when few m/z are
  annotated (tolerance much narrower than the peaks, or a mass defect unlike lipids).
  `run-all` runs it as part 3 (`3_lipids/`) and adds the lipid names to the characterizing
  analyte tables; `"polarity"` and `"ppm"` can be set in the config.
- `msi-stats spatial`: spatial analysis of the pixels of each tissue section, read from imzML
  files (uncompressed, continuous or processed, read without extra dependencies; e.g. exported
  from SCiLS, one per section) or from the MetaboAnalyst spatial format. Moran's I of every m/z
  per section (8 nearest pixels, same values as MetaboAnalyst), its comparison between groups
  with one value per tissue, ion maps with a color scale common to all sections, k-means
  segmentation of all sections together (cluster maps, characterizing m/z, cluster share per
  section and between groups), lipid class maps, export to MetaboAnalyst. Sections exported
  with another feature list than the average file are left out with a warning. `run-all` runs
  it as part 4 (`4_spatial/`) when the data folder contains imzML files.
- `msi-stats run-all --only stats|lipids|spatial` runs only some of the analyses (one or
  more), and `--ppm` sets the mass tolerance of the lipid annotation (default 20 ppm).

### Changed
- `msi-stats --help` lists every command with a one-line description, in the recommended
  order.

### Fixed
- The region names of the average file are matched to the region files as whole names:
  `IR_1` no longer matches `IR_11-Total Ion Count.csv`, which could silently swap regions in
  `region-markers` and `characterizing-analytes`. If no region name matches (e.g. an average
  file from another export), `region-markers` stops with a message saying so, instead of
  `characterizing-analytes` failing with "attempt to get argmax of an empty sequence".
- Region names made only of digits (e.g. `101`) or equal to `NA` are kept as text when a
  step reads the tables of an earlier one (`heatmap-replicates`, `characterizing-analytes`,
  `characterizing-analytes-roc` failed with such names).

## [0.2.1] - 2026-12-17

### Added
- First release on PyPI: `pip install msi-stats`, published from GitHub Actions with
  Trusted Publishing (`.github/workflows/publish.yml`).
- `CONTRIBUTING.md` now covers the conda development setup, what to include in a bug
  report (`run_summary.txt`, configuration, versions), changelog entries for pull requests
  and the package's statistical conventions; the README links to it.

### Changed
- The per-pixel scatter plots (PCA score plot, UMAP, t-SNE) are rasterized inside the SVG,
  so files with up to a million points stay small and open quickly; axes, text and legend
  remain vector graphics.

## [0.2.0] - 2026-12-03

### Added
- `msi-stats sample-level`: comparison of experimental groups with one observation per
  tissue (from the average file), following the MetaboAnalyst workflow: missing-value
  imputation, ANOVA/Kruskal-Wallis or t-test with FDR and Tukey post-hoc, volcano plots,
  group markers, PCA with score statistics, MANOVA and PERMANOVA, PLS-DA with leave-one-out
  cross-validation, permutation test and VIP scores, Random Forest, K-means, clustered
  heatmaps and sample correlation. It also produces the same characterizing-analyte dot plot
  and ROC curves as the per-pixel analysis, and a `metaboanalyst_input.csv` that can be
  uploaded to MetaboAnalyst. Groups are taken from the region names (`IR_6` → `IR`) or from
  an optional `"groups"` mapping in the config.
- `msi-stats run-all [DATA_DIR]`: detects the region and average files in a folder, runs
  every per-pixel step and then `sample-level`, streams each step's output live, skips only
  the steps that depend on a failed one, and writes everything to a `results_<date-time>`
  folder with a `run_summary.txt`, per-step logs and the configuration used.
- Double-click installers and launchers for Windows (`windows/`) and macOS/Linux
  (`mac_linux/`); the macOS/Linux installer also installs Miniforge if missing.
- Tests for many-region datasets, input-path resolution, `sample-level` and `run-all`, and a
  GitHub Actions workflow running them on Linux, macOS and Windows.

### Changed
- Statistics are reported at two levels: per-pixel and pseudo-replicate p/q-values are
  documented as a descriptive ranking (pixels of one section are not independent
  replicates, and comparing segmentation-derived regions is circular), and `sample-level`
  is the inferential analysis. The README, the module documentation, the run summary and
  the paper say so; the paper no longer describes the pseudo-replicates as spatially local
  (they are intensity-based sub-clusters, as the exports contain no pixel coordinates).
- Without `--config`, every command uses `msi_config.json` in `--basedir` if present,
  otherwise recognizes the SCiLS exports there automatically (previously it fell back to the
  file names of the development dataset).
- `run-all` and the launchers are now the recommended way to run the pipeline; the README
  presents the individual subcommands as the alternative.
- Region colors scale to any number of regions (previously limited to 6).
- Fine m/z columns are assigned to peaks using the average file's integration interval.
- The characterizing-analyte dot plot accepts a title, axis name and size-legend label.
- Configuration files saved with a byte-order mark (e.g. by Windows Notepad) are accepted.
- Minimum Python version is now 3.11 (required by scikit-learn ≥ 1.8); the license is
  declared as an SPDX expression, as required by recent setuptools.

### Fixed
- Removed leftover references to the development dataset from docstrings and help texts.
- `pyproject.toml` lists the same authors as the paper.
- `heatmap`, `heatmap-replicates`, `heatmap-replicates-clustered`,
  `characterizing-analytes` and `characterizing-analytes-roc` looked for their input tables
  relative to the current folder instead of `--outdir`.
- `characterizing-analytes-roc` crashed when no analyte had been selected.

### Removed
- The Streamlit interface (`pipeline_app.py`) and the `gui` extra: the launchers and
  `run-all` cover the same use without a browser.
- `requirements.txt` (dependencies are in `pyproject.toml` and `environment.yml`).

## [0.1.0] - 2026-07-23

First release: installable `msi-stats` package with the `analyze`, `heatmap`,
`heatmap-replicates`, `heatmap-replicates-clustered`, `tsne`, `umap`, `fdr`,
`fdr-pseudobulk`, `region-markers`, `characterizing-analytes` and
`characterizing-analytes-roc` subcommands, a Streamlit interface, a synthetic-data test
suite, and the JOSS paper draft.

[Unreleased]: https://github.com/alessiamontano30/msi-analysis/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/alessiamontano30/msi-analysis/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/alessiamontano30/msi-analysis/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/alessiamontano30/msi-analysis/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/alessiamontano30/msi-analysis/releases/tag/v0.1.0
