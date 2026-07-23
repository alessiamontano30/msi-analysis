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
pipeline, or any subset of it, without using the command line.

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

# State of the field

The acquisition software MSI data typically originates from, such as SCiLS Lab, provides
segmentation and basic descriptive statistics, but is commercial, closed-source, and not
scriptable, which makes it a poor fit for a reproducible, version-controllable, automatically
tested analysis workflow. The closest existing open-source alternative is Cardinal
[@bemis2015cardinal], an R/Bioconductor package for the statistical analysis of MSI
experiments that provides its own segmentation and per-feature statistical testing. `msi-stats`
differs from Cardinal in both audience and scope: it targets users of the Python scientific
ecosystem rather than R/Bioconductor, takes an already-segmented dataset as its starting
point rather than performing segmentation itself, and adds three things not offered by either
Cardinal or the acquisition software: pseudobulk-based testing that explicitly corrects for
pixel-level spatial pseudo-replication, a "stepwise" effect-size threshold that documents
exactly which magnitude criterion admitted each analyte instead of applying one fixed cutoff
silently, and a combined dot-plot/ROC-AUC visualization of characterizing analytes adapted
from single-cell and spatial transcriptomics conventions.

# Functionality

Every analysis step is exposed as a subcommand of a single command-line tool, e.g.:

```
$ msi-stats characterizing-analytes --stepwise --config msi_config.json
...
Stepwise selection: q < 0.05 AND (|log2FC| > threshold OR eta2-H > threshold),
threshold starting from (1.0, 0.14) [tier 0] and lowered up to 2 times for
analytes that don't pass...
   11/18 analytes selected

Stepwise thresholds actually used (T# = tier):
T0: log2FC>1.00 OR eta2>0.140 (11 analytes)
```

This example (run on a synthetic four-region dataset, not real acquisition data) shows the
"stepwise" mode in its simplest case, where every selected analyte already clears the default
(tier 0) threshold; on datasets where fewer analytes clear it, the same command reports which
looser tier admitted each remaining one, and which analytes are excluded even at the loosest
tier allowed, rather than silently changing the threshold for the whole dataset. The resulting
selection is rendered as the dot plot shown in \autoref{fig:dotplot}: dot color encodes each
analyte's log2 fold change against the other regions, and dot size encodes its eta-squared
effect size from the omnibus per-analyte test. Region 4 in this synthetic example has no
analyte passing the combined criterion — a pattern also observed in practice, where a region
can be characterized by a broadly muted profile rather than its own up-regulated markers.

![Characterizing-analyte dot plot on a synthetic four-region dataset, produced by the command
above.\label{fig:dotplot}](paper/figures/characterizing_analytes_demo.png)

# Implementation

`msi-stats` is implemented in Python, built on the standard scientific stack: NumPy
[@harris2020numpy] and pandas [@mckinney2010pandas] for data handling, scikit-learn
[@pedregosa2011scikit] for PCA/t-SNE/clustering, `umap-learn` for UMAP, SciPy
[@virtanen2020scipy] and statsmodels [@seabold2010statsmodels] for hypothesis testing,
`fastcluster` [@mullner2013fastcluster] for exact hierarchical clustering scaled to hundreds
of thousands of pixels, and Matplotlib [@hunter2007matplotlib] and seaborn for figures. Each
analysis step is a self-contained module with its own argparse-based command-line interface,
registered as a subcommand of a single dispatcher so that `--help` on any subcommand shows
that module's own options; the same modules are also directly importable for use outside the
CLI. The package ships an automated test suite (pytest) that exercises every subcommand
end-to-end, in dependency order, against a small dataset generated on the fly in the SCiLS
export format, so the tests never depend on real acquisition data and run in well under a
minute.

Two design choices were driven by measurements taken during development rather than by
default library behavior. First, `scipy.cluster.hierarchy.linkage` computes an O(n²) pairwise
distance matrix regardless of method, which is infeasible in memory for MSI regions with tens
of thousands of pixels; `fastcluster`'s `linkage_vector` implements an O(n) memory algorithm
for Euclidean-reducible methods (`ward`, `single`, `centroid`, `median`) and was measured to
use approximately 106 MB where `scipy`'s implementation used approximately 8.2 GB, at the
same 32,000-point input, on the same machine. Second, UMAP was measured to scale
considerably better than t-SNE at this pixel count on the same 45-dimensional synthetic
benchmark data: approximately 77 seconds for 193,000 points versus t-SNE's approximately
5 minutes, which is why the UMAP module defaults to using every pixel while the t-SNE
module defaults to a configurable per-region subsample.

# Availability

`msi-stats` is available under the MIT license from its GitHub repository
[@montano2026msistats], which also hosts the test suite, the Streamlit graphical interface,
and full usage documentation. The package can be installed directly from the repository with
`pip`, or via a `conda` environment file that pins all dependencies to versions verified to
resolve to precompiled binaries on both macOS and Windows.

# AI usage disclosure

Part of the implementation, tests, and documentation were written with the assistance of
Claude Code (Anthropic). Every generated change was reviewed, tested against real and
synthetic data, and validated by the human author before being incorporated into the package.

# Acknowledgements

We thank the colleagues who provided feedback on the analysis workflow during its development.

# References
