---
title: 'msi-stats: A Python pipeline for statistically comparing spatial regions in mass spectrometry imaging data'
tags:
  - Python
  - mass spectrometry imaging
  - MALDI
  - spatial omics
  - dimensionality reduction
  - false discovery rate
authors:
  - name: Alessia Montano
    orcid: 0009-0004-7726-3930
    affiliation: 1
affiliations:
  - name: Università degli studi di Torino, Italy
    index: 1
date: 23 July 2026
bibliography: paper.bib
---

# Summary

Matrix-assisted laser desorption/ionization mass spectrometry imaging (MALDI-MSI) measures
the intensity of hundreds of molecular species (m/z values) across thousands to hundreds of
thousands of spatial pixels on a tissue section. A common first analysis step, often performed
in commercial acquisition software such as SCiLS Lab, is an unsupervised segmentation of the
tissue into spatial regions or clusters. `msi-stats` picks up from that point: given the
per-pixel intensity matrices for each region and a shared list of nominal m/z peaks, it builds
a reproducible statistical workflow to characterize how those regions differ from one another.

The package groups the fine m/z channels exported by the acquisition software into real
nominal peaks, applies a log2 and auto-scaling normalization, and offers principal component
analysis (PCA) with one-way ANOVA, post-hoc Tukey HSD, and MANOVA on the resulting scores.
Two complementary non-linear embeddings, t-SNE [@vandermaaten2008tsne] and UMAP
[@mcinnes2018umap], are provided alongside embedding-quality diagnostics (trustworthiness,
silhouette score) and a region-separation test on the embedding coordinates. A per-analyte
hypothesis testing module (Kruskal-Wallis or ANOVA, with Benjamini-Hochberg false discovery
rate correction [@benjamini1995fdr]) identifies which m/z values differ significantly between
regions, computed both on raw pixels and on spatially-informed pseudo-replicates to guard
against pseudo-replication inflating significance [@squair2021pseudoreplication]. A final
module combines this statistical significance with an effect-size criterion (log2 fold change
and eta-squared, using conventional thresholds for a "large effect" [@cohen1988statistical])
to select "characterizing" analytes per region, visualized as a dot plot in the style used for
marker genes in single-cell and spatial transcriptomics, together with one-vs-rest ROC/AUC
curves quantifying each analyte's per-pixel discriminative power. Every step is exposed as a
subcommand of a single command-line tool (`msi-stats`), with an optional Streamlit graphical
interface that resolves dependencies between steps automatically and lets a user run the full
pipeline, or any subset of it, without using the command line. \autoref{fig:dotplot} shows
this dot plot on a synthetic dataset with four regions, three of which have distinct
characterizing analytes and one of which does not — a pattern also seen in practice, where a
region can be characterized by a broadly muted profile rather than its own up-regulated
markers.

![Characterizing-analyte dot plot on a synthetic four-region dataset. Dot color encodes each
analyte's log2 fold change against the other regions; dot size encodes its eta-squared effect
size from the omnibus per-analyte test. Analytes are grouped by the region that best
characterizes them; region 4 has none passing the combined significance and effect-size
criterion.\label{fig:dotplot}](paper/figures/characterizing_analytes_demo.png)

# Statement of need

Researchers analyzing MSI data need to go from "these regions look different" to a
statistically defensible answer about which molecular species differ, by how much, and how
reliably. Two methodological issues make this harder than it first appears. First, MSI pixels
within a region are not independent observations: neighboring pixels share the same local
tissue biology, so treating each pixel as an independent replicate in a hypothesis test is a
form of pseudo-replication that inflates statistical significance, an issue well documented in
the related single-cell and spatial transcriptomics literature
[@squair2021pseudoreplication]. Second, a linear method like PCA and non-linear embeddings
like t-SNE or UMAP answer different questions about region separation, and the choice of
effect-size threshold for declaring an analyte "characterizing" of a region is easy to leave
implicit or inconsistent between analyses. `msi-stats` addresses both issues directly: its
pseudobulk testing module aggregates pixels into spatially-local sub-clusters before testing,
and its characterizing-analyte selection combines a significance criterion with an explicit,
adjustable effect-size threshold, with a "stepwise" mode that documents exactly which
threshold admitted each analyte rather than silently applying a single cutoff. The package
targets researchers and core facilities who already perform MSI segmentation in dedicated
acquisition software and need an open, scriptable, and testable statistical layer on top of
that segmentation, rather than a full reimplementation of MSI preprocessing or peak-picking.
The closest existing open-source alternative is Cardinal [@bemis2015cardinal], an R/Bioconductor
package for the statistical analysis of MSI experiments; `msi-stats` instead targets users of
the Python scientific ecosystem, and adds the pseudobulk-based testing, stepwise effect-size
selection, and combined dot-plot/ROC characterizing-analyte workflow described above.

# Implementation

`msi-stats` is implemented in Python, built on the standard scientific stack:
pandas [@mckinney2010pandas] and NumPy for data handling, scikit-learn [@pedregosa2011scikit]
for PCA/t-SNE/clustering, `umap-learn` for UMAP, SciPy and statsmodels for hypothesis testing,
`fastcluster` [@mullner2013fastcluster] for exact hierarchical clustering scaled to hundreds
of thousands of pixels, and Matplotlib [@hunter2007matplotlib] and seaborn for figures. Each
analysis step is a self-contained module with its own command-line interface, and the package
ships an automated test suite (pytest) that exercises every step end-to-end against a small
synthetic dataset, independent of any real acquisition data.

# Acknowledgements

We thank the colleagues who provided feedback on the analysis workflow during its development.
Part of the implementation, tests, and documentation were written with the assistance of
Claude Code (Anthropic); every generated change was reviewed, tested against real and
synthetic data, and validated by the human author before being incorporated into the package.

# References
