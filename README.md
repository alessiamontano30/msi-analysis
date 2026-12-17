# msi-stats — statistical analysis pipeline for mass spectrometry imaging (MALDI-MSI) data

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24786502.svg)](https://doi.org/10.5281/zenodo.24786502)

Python pipeline for comparing spatial regions/clusters in MALDI mass spectrometry imaging data
(exported from SCiLS Lab): PCA, t-SNE, UMAP, per-analyte statistical testing with FDR
correction, selection of characterizing analytes per region, and ROC curves, plus a
MetaboAnalyst-style comparison of experimental groups with one point per tissue. One command
(`msi-stats run-all`) runs everything; double-click launchers for Windows, macOS and Linux do
the same without a terminal.

## What it does

Starting from SCiLS-exported CSV files (one file per region/cluster with the intensity of many
"fine" m/z columns per pixel, plus an "average" file with the real nominal peaks), the pipeline:

1. Groups the fine columns into real nominal peaks (by each peak's SCiLS integration interval)
   and builds a pixel × m/z matrix, with log2 + auto-scaling normalization.
2. Runs PCA with region-separation statistics (ANOVA, Tukey HSD, MANOVA, effect sizes).
3. Offers complementary non-linear embeddings (t-SNE, UMAP) with embedding-quality statistics
   (trustworthiness, silhouette) and region-separation statistics.
4. Generates aggregated and per-pixel heatmaps (with scalable exact hierarchical clustering via
   `fastcluster` for hundreds of thousands of pixels).
5. Ranks the analytes (m/z) by how much they differ between regions: per-analyte tests with
   Benjamini-Hochberg FDR and effect sizes, on raw pixels and on pseudo-replicates
   (per-region sub-clusters of pixels).
6. Selects the "characterizing" analytes for each region (q-value + effect-size criterion)
   and visualizes them as a dot plot, with supporting ROC/AUC curves.
7. Compares experimental groups at the sample level (one point per tissue, from the average
   file), MetaboAnalyst-style: ANOVA/t-test + FDR, volcano plots, PCA + PERMANOVA, PLS-DA with
   leave-one-out cross-validation and permutation test, clustered heatmaps, Random Forest,
   K-means.
8. Annotates the m/z as putative lipids by exact mass (MS1, sum composition such as
   `PC 34:1`) and profiles the lipid classes: share of each class, chain length and
   unsaturation, per region (descriptive) and per experimental group with one observation per
   tissue (inferential).
9. From imzML files with the pixel positions (one per tissue section, exported from SCiLS),
   analyses the spatial organization: ion maps on a common color scale, spatial
   autocorrelation of each m/z (Moran's I), unsupervised segmentation of all sections
   together, lipid class maps, and export to the MetaboAnalyst spatial format.

### How to read the statistics

- **Per pixel (steps 2-6) is descriptive.** Pixels, and sub-clusters of pixels, from the same
  tissue section are not independent biological replicates, so their p/q-values are not
  calibrated: with pixels almost everything is significant, and with pseudo-replicates the
  values depend on the number of sub-clusters (`--n-clusters`). In addition, if the regions
  are segments computed from the same spectra (e.g. SCiLS segmentation), asking which m/z
  differ between them is circular. Use these results to rank and describe the analytes,
  together with the effect size and the AUC.
- **Lipid names (step 8) are putative.** An exact mass cannot tell isomers apart (PC 34:1 is
  also PE 37:1; its chains could be 16:0/18:1 or 18:0/16:1) nor rule out a non-lipid with the
  same mass. Each annotation carries flags (several candidates, uncommon ion, possible 13C
  isotope); confirm key lipids with MS/MS or a standard.
- **Spatial (step 9) is descriptive within a section.** Moran's I measures how much an m/z
  forms coherent areas rather than scattered pixels; with thousands of pixels almost every m/z
  is "significant", so read the value of I, not its p-value. A spatial pattern can also come
  from the matrix or the acquisition: check the maps. A segmentation cluster found in one or
  few sections often reflects a batch or export difference, not biology.
- **Per sample (step 7, the per-group lipid profile of step 8 and the group comparisons of
  step 9) is inferential.** Each tissue is one observation, so this is the analysis to use to
  test whether experimental conditions differ. It needs at least 2 (better 3 or more) tissues
  per group.

## Requirements

- [conda](https://docs.conda.io/): [Miniforge](https://github.com/conda-forge/miniforge)
  recommended (Miniconda or Anaconda also work). The macOS/Linux double-click installer installs
  it for you; on Windows install Miniforge first (https://conda-forge.org/download/), then run
  `windows/INSTALL.bat`.
- RAM: 16 GB for a typical dataset (~10 tissues, ~300,000 pixels); 32 GB recommended for ~30
  tissues (~1 million pixels).
- Your own SCiLS export files (not included in this repository — see "Preparing your data"
  below)

## Recommended: run the whole analysis in one go

This is the preferred way to use the pipeline. Put the region CSV files exported from SCiLS
(one per region/tissue, e.g. `IR_6-Total Ion Count.csv`) and the "average" file in one folder,
then:

**With a double click (no terminal):**
- Windows: `windows/INSTALL.bat` once to install, then `windows/RUN_ANALYSIS.bat`
  (see `windows/INSTRUCTIONS.txt`).
- macOS/Linux: `mac_linux/INSTALL.command` once to install (it also installs Miniforge if
  missing), then `mac_linux/RUN_ANALYSIS.command` (double click on macOS,
  `./RUN_ANALYSIS.command` from a terminal on Linux; see `mac_linux/INSTRUCTIONS.txt`).

A window asks for the data folder; nothing else needs to be set.

**From a terminal** (after the installation below):

```bash
msi-stats run-all "path/to/data folder"                  # everything
msi-stats run-all "path/to/data folder" --only stats     # only the statistics (per pixel + per sample)
msi-stats run-all "path/to/data folder" --only lipids    # only the lipid annotation
msi-stats run-all "path/to/data folder" --only spatial   # only the spatial analysis (needs imzML files)
msi-stats run-all "path/to/data folder" --only lipids --ppm 10   # another mass tolerance
```

`--only` takes one or more of `stats`, `lipids`, `spatial` (put the data folder first).

The files are recognized automatically (the configuration used is saved as
`msi_config_used.json` in the results folder), or put an `msi_config.json` in the folder. It
runs every per-pixel step and then the sample-level analysis, shows each step's output live,
keeps going if one step fails
(skipping only the steps that depend on it), and writes everything into a new
`results_<date-time>` folder inside the data folder, with a `run_summary.txt`. Experimental
groups for the sample-level part are taken from the region names (`IR_6` → `IR`) or from an
optional `"groups"` mapping in the config. `--skip-tsne` / `--skip-umap` skip the two slowest
steps. A third part annotates the lipids (`3_lipids/`): set the ion mode with `"polarity":
"positive"` or `"negative"` in `msi_config.json` (positive is assumed otherwise) and, if
needed, the mass tolerance with `--ppm` or `"ppm"` in the config (default 20, suited to
MALDI-TOF; lower it on high-resolution instruments); `--skip-lipids` skips it. If the data folder, or a sub-folder,
also contains imzML files (one per tissue section, exported from SCiLS with the same feature
list as the average file), a fourth part analyses them spatially (`4_spatial/`);
`--skip-spatial` skips it.

How long it takes, measured on a 24 GB laptop: about 20 minutes for 9 tissues (~300,000
pixels) without t-SNE/UMAP; for ~1 million pixels (30 tissues) every step completes, the
slowest being UMAP (~26 min), t-SNE and exact per-pixel clustering (under an hour each), with a
peak of ~11 GB of RAM. Steps can run for minutes without printing anything: they are working,
not stuck.

## Installation (for `run-all` from a terminal and for single commands)

```bash
conda env create -f environment.yml
conda activate msi-stats
pip install -e .
```

This installs the `msi-stats` package and its `msi-stats` command-line tool. For the test
suite, add the optional development extra:

```bash
pip install -e ".[dev]"   # + pytest
```

The released package can also be installed from PyPI without cloning the repository:
`pip install msi-stats` (ideally inside the conda environment above). The double-click
launchers and `environment.yml` are only in the repository.

Without conda, `pip install -e .` alone will pull in the core dependencies from PyPI. Note that
`fastcluster` may then have to be compiled (requiring a C++ compiler, which often fails on
Windows); conda installs a precompiled version.

## Alternative: run single steps with the `msi-stats` package

The same analyses are available as separate subcommands of the installed package, for
running only some steps, changing their options, or using the functions from Python.

### Configuration file

Needed for single commands, and optional with `run-all` (e.g. to set `groups`):

1. Copy `msi_config.example.json` into the data folder and rename it `msi_config.json`.
2. Edit it:
   - `region_files`: maps a region label (e.g. `"R1_name"`) → the CSV filename for that region.
   - `average_file`: the average file's name.
   - `groups`: optional, region label → experimental group, used by the sample-level
     analysis. Without it the group is the region name up to its last underscore
     (`IR_6` → `IR`); each group needs at least 2 tissues.
   - `mz_gap_da` / `mz_match_tol_da` / `pseudocount`: optional, sensible defaults already set.
     Fine m/z columns are assigned to peaks using the average file's `Interval Width (+/- Da)`;
     `mz_gap_da` / `mz_match_tol_da` are only a fallback for exports without that column.

Data files should never be committed to git (see `.gitignore`): they stay local to each
user/sample.

### Commands

Run these from the data folder (where `msi_config.json` is), or point to it with
`--basedir`. Recommended order (the first four produce the core outputs; the rest are complementary
analyses, mostly independent of each other):

```bash
msi-stats analyze --config msi_config.json
msi-stats heatmap --config msi_config.json
msi-stats heatmap-replicates --config msi_config.json
msi-stats heatmap-replicates-clustered --config msi_config.json
msi-stats tsne --config msi_config.json
msi-stats umap --config msi_config.json
msi-stats fdr --config msi_config.json
msi-stats fdr-pseudobulk --config msi_config.json
msi-stats region-markers --config msi_config.json
msi-stats characterizing-analytes --config msi_config.json --stepwise
msi-stats characterizing-analytes-roc --config msi_config.json
msi-stats sample-level --config msi_config.json
msi-stats lipids --config msi_config.json --polarity positive --ppm 20
msi-stats spatial --config msi_config.json --lipid-classes
```

`lipids` reads only the average file. It writes the annotation (`lipid_annotation.csv`, one
row per m/z with the top candidate, flags and, in `all_classes`, every class the m/z could
belong to with its candidates and ppm error; `lipid_annotation_all_candidates.csv`), the
per-region class profiles and, when there are at least 2 groups of at least 2 tissues, the
per-group tests (`lipid_class_group_tests.csv`). `--annotate-table` adds the lipid names to
any table with an `mz` column, e.g. `characterizing_analytes_stepwise.csv`. If few m/z are
annotated it says why it may be (peaks much wider than the tolerance, or a mass defect unlike
that of lipids).

`spatial` reads the imzML files of the data folder (section name = file name up to the first
`-`, e.g. `IR_6-Total Ion Count.imzML`, matched to the region names and groups of the config;
or list them in the config as `"imzml_files"`), or a MetaboAnalyst spatial table
(`--ma-intensity`, `--ma-meta`). A section whose imzML has another m/z axis than the average
file is left out, with a warning (`--include-binned` keeps it, summing the intensities inside
each peak interval). It writes Moran's I per m/z and section (`spatial_morans_i_*.csv`; the
values match MetaboAnalyst's on its brain example), its comparison between groups with one
value per tissue, ion maps (`--mz`, or `--mz-table` with an `mz` column, otherwise the most
spatially structured m/z), the k-means segmentation (`--k`, default 5) with the cluster share
per section and between groups, lipid class maps (`--lipid-classes`) and, with
`--export-metaboanalyst`, the `<section>_intensity.csv` / `_meta.csv` files for MetaboAnalyst.

`characterizing-analytes` and `characterizing-analytes-roc` depend on the outputs of
`fdr-pseudobulk` and `region-markers` (read from CSV, not recomputed) — rerun them afterwards
if you change upstream parameters. Run `msi-stats` on its own to list every available command,
and `msi-stats <command> --help` for that command's full list of options.

Output: tables in `pca_output/tables/`, figures in `pca_output/figures/` (`sample-level`:
`sample_level_output/`, or the folder given with `--outdir`). Every command resolves the
tables written by earlier steps under `--outdir`, so they can be launched from any folder.

## Running the tests

The test suite runs against small synthetic datasets (generated on the fly, not real MSI
data) and takes a few minutes:

```bash
pip install pytest  # or: conda install -c conda-forge pytest (already in environment.yml)
pytest tests/
```

They also run automatically on Linux, macOS and Windows on every push (GitHub Actions,
`.github/workflows/tests.yml`). It covers the core parsing/preprocessing functions (`tests/test_core_functions.py`), a full
end-to-end run of the per-pixel commands in their dependency order
(`tests/test_pipeline_integration.py`), datasets with many regions
(`tests/test_heatmap_many_regions.py`), input paths resolved independently of the working
folder (`tests/test_input_paths.py`), and the sample-level analysis and `run-all`
(`tests/test_sample_level_and_run_all.py`).

## Repository structure

```
src/msi_stats/                             # the installable package (one module per command + CLI dispatcher)
tests/                                     # automated test suite (synthetic data)
windows/                                   # double-click installer/launcher + instructions for Windows
mac_linux/                                 # same for macOS/Linux
pyproject.toml                             # package metadata, dependencies, `msi-stats` entry point
CHANGELOG.md                               # changes between releases
msi_config.example.json                    # configuration template to copy
environment.yml                            # conda environment (used by the installers)
```

## Contributing

Bug reports, questions and pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Citing

If you use `msi-stats`, please cite it with its Zenodo DOI,
[10.5281/zenodo.24786502](https://doi.org/10.5281/zenodo.24786502) (all versions; each release
also has its own DOI). `CITATION.cff` has the full reference, and GitHub's "Cite this
repository" button exports it.

## License

MIT — see [LICENSE](LICENSE).

## Development note

Part of this package's implementation, tests, and documentation were written with the
assistance of Claude Code (Anthropic). Every generated change was reviewed, tested against
real and synthetic data, and validated by the human author before being incorporated.
