# msi-stats — statistical analysis pipeline for mass spectrometry imaging (MALDI-MSI) data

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
2. Runs PCA with region-separation statistics (ANOVA, Tukey HSD, MANOVA).
3. Offers complementary non-linear embeddings (t-SNE, UMAP) with embedding-quality statistics
   (trustworthiness, silhouette) and region-separation tests.
4. Generates aggregated and per-pixel heatmaps (with scalable exact hierarchical clustering via
   `fastcluster` for hundreds of thousands of pixels).
5. Tests which analytes (m/z) differ significantly between regions, with FDR correction
   (Benjamini-Hochberg) — both on raw pixels and on pseudo-replicates (to avoid
   pseudo-replication caused by spatial autocorrelation between pixels).
6. Selects the "characterizing" analytes for each region (statistical criterion + effect-size
   criterion) and visualizes them as a dot plot, with supporting ROC/AUC curves.
7. Compares experimental groups at the sample level (one point per tissue, from the average
   file), MetaboAnalyst-style: ANOVA/t-test + FDR, volcano plots, PCA + PERMANOVA, PLS-DA with
   leave-one-out cross-validation and permutation test, clustered heatmaps, Random Forest,
   K-means. Pixels are not independent replicates: this is the analysis to use when the
   question is whether conditions differ.

## Requirements

- [conda](https://docs.conda.io/): [Miniforge](https://github.com/conda-forge/miniforge)
  recommended (Miniconda or Anaconda also work). The double-click installers install it for you
  on macOS/Linux and explain how on Windows.
- RAM: 16 GB for a typical dataset (~10 tissues, ~300,000 pixels); 32 GB recommended for ~30
  tissues (~1 million pixels).
- Your own SCiLS export files (not included in this repository — see "Preparing your data"
  below)

## Installation

```bash
conda env create -f environment.yml
conda activate msi-stats
pip install -e .
```

This installs the `msi-stats` package and its `msi-stats` command-line tool. Two optional
extras are available if you need them:

```bash
pip install -e ".[gui]"   # + Streamlit, for pipeline_app.py
pip install -e ".[dev]"   # + pytest, for the test suite
```

Without conda, `pip install -e .` alone will pull in the core dependencies from PyPI.

## Preparing your data

Put the region CSV files exported from SCiLS (one per region/tissue, e.g.
`IR_6-Total Ion Count.csv`) and the "average" file in one folder. For `msi-stats run-all` and
the double-click launchers that is all: the files are recognized automatically and the
configuration used is saved as `msi_config_used.json` in the results folder.

To run single commands, or to set things the automatic detection can't guess, write a config:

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

## Usage — everything with one command

```bash
msi-stats run-all "path/to/data folder"
```

The data folder must contain the SCiLS region CSVs and the average file; they are recognized
automatically (or put an `msi_config.json` in the folder). It runs every per-pixel step and
then the sample-level analysis, shows each step's output live, keeps going if one step fails
(skipping only the steps that depend on it), and writes everything into a new
`results_<date-time>` folder inside the data folder, with a `run_summary.txt`. Experimental
groups for the sample-level part are taken from the region names (`IR_6` → `IR`) or from an
optional `"groups"` mapping in the config. `--skip-tsne` / `--skip-umap` skip the two slowest
steps.

How long it takes, measured on a 24 GB laptop: about 20 minutes for 9 tissues (~300,000
pixels) without t-SNE/UMAP; for ~1 million pixels (30 tissues) every step completes, the
slowest being UMAP (~26 min), t-SNE and exact per-pixel clustering (under an hour each), with a
peak of ~11 GB of RAM. Steps can run for minutes without printing anything: they are working,
not stuck.

**Users without programming experience** (instructions in Italian):
- Windows: see `windows/ISTRUZIONI.txt`: `windows/INSTALLA.bat` installs everything once,
  `windows/AVVIA_ANALISI.bat` runs the analysis with a double click.
- macOS/Linux: see `mac_linux/ISTRUZIONI.txt`: `mac_linux/INSTALLA.command` installs
  everything once (including Miniforge, if missing), `mac_linux/AVVIA_ANALISI.command` runs the
  analysis (double click on macOS, `./AVVIA_ANALISI.command` from a terminal on Linux).

## Usage — graphical interface

```bash
streamlit run pipeline_app.py
```

A page opens in your browser: select your configuration file in the sidebar, check the outputs
you need (dependencies between steps are resolved automatically), and click "Run". Live logs,
downloadable tables and figures at the end. The interface covers the per-pixel steps only; for
the sample-level analysis and for large datasets use `run-all` (very large figures, such as
UMAP/t-SNE scatter plots of a million pixels, can make the browser page slow).

## Usage — command line

Run these from the project's root folder (the same folder as your `msi_config.json` and data
files). Recommended order (the first four produce the core outputs; the rest are complementary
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
```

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

It covers the core parsing/preprocessing functions (`tests/test_core_functions.py`), a full
end-to-end run of the per-pixel commands in their dependency order
(`tests/test_pipeline_integration.py`), datasets with many regions
(`tests/test_heatmap_many_regions.py`), input paths resolved independently of the working
folder (`tests/test_input_paths.py`), and the sample-level analysis and `run-all`
(`tests/test_sample_level_and_run_all.py`).

## Repository structure

```
src/msi_stats/                             # the installable package (one module per command + CLI dispatcher)
tests/                                     # automated test suite (synthetic data)
pipeline_app.py                            # graphical interface (Streamlit)
windows/                                   # double-click installer/launcher + instructions for Windows
mac_linux/                                 # same for macOS/Linux
pyproject.toml                             # package metadata, dependencies, `msi-stats` entry point
msi_config.example.json                    # configuration template to copy
environment.yml / requirements.txt         # dependencies (conda / pip, non-package installs)
```

## License

MIT — see [LICENSE](LICENSE).

## Development note

Part of this package's implementation, tests, and documentation were written with the
assistance of Claude Code (Anthropic). Every generated change was reviewed, tested against
real and synthetic data, and validated by the human author before being incorporated.
