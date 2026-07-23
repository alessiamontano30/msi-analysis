# MSI-PCA — statistical analysis pipeline for mass spectrometry imaging (MALDI-MSI) data

Python pipeline for comparing spatial regions/clusters in MALDI mass spectrometry imaging data
(exported from SCiLS Lab): PCA, t-SNE, UMAP, per-analyte statistical testing with FDR
correction, selection of characterizing analytes per region, and ROC curves — with an optional
graphical interface (`pipeline_app.py`) that runs the whole pipeline without needing the
command line.

## What it does

Starting from SCiLS-exported CSV files (one file per region/cluster with the intensity of many
"fine" m/z columns per pixel, plus an "average" file with the real nominal peaks), the pipeline:

1. Groups the fine columns into real nominal peaks and builds a pixel × m/z matrix, with log2 +
   auto-scaling normalization.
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

## Requirements

- [conda](https://docs.conda.io/) (Miniconda or Anaconda)
- Your own SCiLS export files (not included in this repository — see "Preparing your data"
  below)

## Installation

```bash
conda env create -f environment.yml
conda activate msi-pca
```

Alternatively, with an existing Python environment:

```bash
pip install -r requirements.txt
```

## Preparing your data

1. Copy `msi_config.example.json`, rename it (e.g. `msi_config.json`), and place it in the
   project's root folder (the same folder as this README, not inside `script/`).
2. In the same place, copy the region CSV files exported from SCiLS and the "average" file.
3. Edit `msi_config.json`:
   - `region_files`: maps a region label (e.g. `"R1_name"`) → the CSV filename for that region.
   - `average_file`: the average file's name.
   - `mz_gap_da` / `mz_match_tol_da` / `pseudocount`: optional, sensible defaults already set.

Data files should never be placed inside `script/` and should never be committed to git (see
`.gitignore`) — they stay local to each user/sample.

## Usage — graphical interface (recommended)

```bash
streamlit run pipeline_app.py
```

A page opens in your browser: select your configuration file in the sidebar, check the outputs
you need (dependencies between steps are resolved automatically), and click "Run". Live logs,
downloadable tables and figures at the end.

## Usage — command line

The scripts live in `script/` and are run with `--config` pointing to your configuration file.
Recommended order (the first four produce the core outputs; the rest are complementary
analyses, mostly independent of each other):

```bash
cd script
python3 pca_msi_analysis.py --basedir .. --config ../msi_config.json
python3 pca_heatmap.py --basedir .. --config ../msi_config.json
python3 pca_heatmap_replicates.py --basedir .. --config ../msi_config.json
python3 pca_heatmap_replicates_clustered.py --basedir .. --config ../msi_config.json
python3 pca_msi_tsne.py --basedir .. --config ../msi_config.json
python3 pca_msi_umap.py --basedir .. --config ../msi_config.json
python3 pca_msi_fdr.py --basedir .. --config ../msi_config.json
python3 pca_msi_fdr_pseudobulk.py --basedir .. --config ../msi_config.json
python3 pca_msi_region_markers.py --basedir .. --config ../msi_config.json
python3 pca_msi_characterizing_analytes.py --basedir .. --config ../msi_config.json --stepwise
python3 pca_msi_characterizing_analytes_roc.py --basedir .. --config ../msi_config.json
```

`pca_msi_characterizing_analytes.py` and `pca_msi_characterizing_analytes_roc.py` depend on
the outputs of `pca_msi_fdr_pseudobulk.py` and `pca_msi_region_markers.py` (read from CSV, not
recomputed) — rerun them afterwards if you change upstream parameters. Every script accepts
`--help` for the full list of options.

Output: tables in `pca_output/tables/`, figures in `pca_output/figures/`.

## Running the tests

The test suite runs against a small synthetic dataset (generated on the fly, not real MSI
data) and takes well under a minute:

```bash
pip install pytest  # or: conda install -c conda-forge pytest (already in environment.yml)
pytest tests/
```

It covers the core parsing/preprocessing functions (`tests/test_core_functions.py`) and a
full end-to-end run of all 11 scripts in their dependency order
(`tests/test_pipeline_integration.py`).

## Repository structure

```
script/                                    # the 11 pipeline scripts
tests/                                      # automated test suite (synthetic data)
pipeline_app.py                            # graphical interface (Streamlit)
msi_config.example.json                    # configuration template to copy
environment.yml / requirements.txt         # dependencies
```

## License

MIT — see [LICENSE](LICENSE).
