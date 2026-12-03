# msi-stats — statistical analysis pipeline for mass spectrometry imaging (MALDI-MSI) data

Python pipeline for comparing spatial regions/clusters in MALDI mass spectrometry imaging data
(exported from SCiLS Lab): PCA, t-SNE, UMAP, per-analyte statistical testing with FDR
correction, selection of characterizing analytes per region, and ROC curves — with an optional
graphical interface (`pipeline_app.py`) that runs the whole pipeline without needing the
command line.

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

- [conda](https://docs.conda.io/) (Miniconda or Anaconda)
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

1. Copy `msi_config.example.json`, rename it (e.g. `msi_config.json`), and place it in the
   project's root folder (the same folder as this README, not inside `script/`).
2. In the same place, copy the region CSV files exported from SCiLS and the "average" file.
3. Edit `msi_config.json`:
   - `region_files`: maps a region label (e.g. `"R1_name"`) → the CSV filename for that region.
   - `average_file`: the average file's name.
   - `mz_gap_da` / `mz_match_tol_da` / `pseudocount`: optional, sensible defaults already set.
     Fine m/z columns are assigned to peaks using the average file's `Interval Width (+/- Da)`;
     `mz_gap_da` / `mz_match_tol_da` are only a fallback for exports without that column.

Data files should never be placed inside `script/` and should never be committed to git (see
`.gitignore`) — they stay local to each user/sample.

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
downloadable tables and figures at the end.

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

Output: tables in `pca_output/tables/`, figures in `pca_output/figures/`.

## Running the tests

The test suite runs against a small synthetic dataset (generated on the fly, not real MSI
data) and takes well under a minute:

```bash
pip install pytest  # or: conda install -c conda-forge pytest (already in environment.yml)
pytest tests/
```

It covers the core parsing/preprocessing functions (`tests/test_core_functions.py`) and a
full end-to-end run of all 11 CLI commands in their dependency order
(`tests/test_pipeline_integration.py`).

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
