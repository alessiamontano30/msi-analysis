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
    affiliation: '1'
  - name: Gabriella Doronzo
    orcid: 0000-0002-3693-8178
    affiliation: '1'
  - name: Alessandra Merlini
    orcid: 0000-0002-5280-1411
    affiliation: '1'
affiliations:
  - index: 1
    name: Università degli studi di Torino, Italy
date: 23 July 2026
bibliography: paper.bib
---

# Summary

Mass spectrometry imaging (MSI) is a technique that measures the abundance of hundreds of
molecules directly on a thin slice of tissue, producing, for each molecule, an image showing
where in the tissue it is more or less abundant. A common early analysis step is to group the
image's pixels into a handful of spatial regions that look similar to each other — for
example, corresponding to different tissue types or a tumor versus surrounding healthy tissue.
The next question is usually: which molecules actually differ between these regions, and how
confident can we be about that difference? `msi-stats` is a Python tool that answers this
question. Given the per-pixel measurements for each region, it applies principal component
analysis and two complementary non-linear visualization methods (t-SNE and UMAP) to check how
distinct the regions are, runs statistical tests to find which molecules differ significantly
between regions while correcting for the fact that neighboring pixels are not fully
independent measurements, and highlights the molecules that best characterize each region in
an easy-to-read plot. When several tissues per experimental condition are available, it also
compares the conditions at the tissue level, treating each tissue rather than each pixel as a
replicate. A single command, or a double-click launcher on Windows, macOS and Linux, runs the
whole analysis, so it can be used by researchers with or without a programming background.

# Statement of need

Researchers analyzing MSI data need to go from "these regions look different" to a
statistically defensible answer about which molecular species differ, by how much, and how
reliably. Two methodological issues make this harder than it first appears. First, MSI pixels
within a region are not independent observations: neighboring pixels share the same local
tissue biology, so treating each pixel as an independent replicate in a hypothesis test is a
form of pseudo-replication that inflates statistical significance, an issue well documented in
the related single-cell and spatial transcriptomics literature
[@squair2021pseudoreplication]. Second, a linear method like PCA and non-linear embeddings
like t-SNE [@vandermaaten2008tsne] or UMAP [@mcinnes2018umap] answer different questions about
region separation, and the choice of effect-size threshold for declaring an analyte
"characterizing" of a region is easy to leave implicit or inconsistent between analyses.
`msi-stats` addresses both issues directly: its pseudobulk testing module aggregates pixels
into spatially-local sub-clusters before testing, and its characterizing-analyte selection
combines a significance criterion (Benjamini-Hochberg false discovery rate
[@benjamini1995fdr]) with an explicit, adjustable effect-size threshold (log2 fold change and
eta-squared, using conventional thresholds for a "large effect" [@cohen1988statistical]), with
a "stepwise" mode that documents exactly which threshold admitted each analyte rather than
silently applying a single cutoff. Pseudobulk testing compares regions within an acquisition;
comparing experimental conditions additionally requires biological replicates, so `msi-stats`
also offers a sample-level analysis with one observation per tissue, following the workflow of
MetaboAnalyst [@pang2024metaboanalyst]: ANOVA or t-tests with FDR correction, volcano plots,
PCA with PERMANOVA [@anderson2001permanova], and PLS-DA whose apparent separation is checked
by leave-one-out cross-validation and a permutation test. The package targets researchers and core facilities who
already perform MSI segmentation in dedicated acquisition software and need an open,
scriptable, and testable statistical layer on top of that segmentation, rather than a full
reimplementation of MSI preprocessing or peak-picking.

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
silently, and a combined dot-plot/ROC-AUC visualization of characterizing analytes, shown in
\autoref{fig:dotplot} and adapted from the marker-gene dot plot convention popularized for
single-cell data by Scanpy [@wolf2018scanpy], which to our knowledge has not previously been
applied to MSI analytes. Building a standalone Python package, rather than contributing
pseudobulk testing to Cardinal, lets `msi-stats` reuse the Python scientific stack its target
users already work in, and allowed the workflow to be designed around pseudobulk testing and an
explicit effect-size threshold from the outset. MetaboAnalyst provides the sample-level
statistics as a web service starting from a sample-by-feature table; `msi-stats` builds that
table directly from the acquisition software's export, runs it alongside the per-pixel
analysis, and draws the same characterizing-analyte dot plot at both levels.

![Characterizing-analyte dot plot on a synthetic four-region dataset (not real acquisition
data): dot color encodes each analyte's log2 fold change against the other regions, dot size
encodes its eta-squared effect size. Region 4 has no analyte passing the combined significance
and effect-size criterion, a pattern also observed in practice, where a region can be
characterized by a broadly muted profile rather than its own up-regulated
markers.\label{fig:dotplot}](paper/figures/characterizing_analytes_demo.png)

# Software design

Each analysis step (PCA, the two embeddings, the two per-analyte tests, the heatmap
variants, characterizing-analyte selection, its ROC/AUC companion, and the sample-level
analysis) is implemented as an independent, independently-testable module, but exposed to the
user as a subcommand of a single `msi-stats` entry point rather than as separate console
scripts. This mirrors
the subcommand design of tools like `git` or `docker`: a user only needs to discover and
remember one command name, `--help` on any subcommand documents only that step's own options,
and modules that build on another (e.g. UMAP reusing the pseudobulk-testing module to test
region separation on embedding coordinates) do so through ordinary Python imports rather than
by shelling out, keeping the dependency between steps explicit and importable outside the CLI
as well. A `run-all` subcommand recognizes the exported files in a folder, runs every step as a
separate process while streaming its output, and skips only the steps whose inputs failed;
double-click launchers for Windows, macOS and Linux wrap it for users who never open a
terminal.

Two further design choices were driven by measurements taken during development rather than by
default library behavior, because MSI datasets routinely reach hundreds of thousands of
pixels, at which point an algorithm's scaling determines whether a step is merely slow or
simply infeasible on a researcher's own laptop. First, `scipy.cluster.hierarchy.linkage`
computes an O(n²) pairwise distance matrix regardless of method; `fastcluster`'s
`linkage_vector` [@mullner2013fastcluster] implements an O(n) memory algorithm for
Euclidean-reducible methods (`ward`, `single`, `centroid`, `median`) and was measured to use
approximately 106 MB where `scipy`'s implementation used approximately 8.2 GB, at the same
32,000-point input, on the same machine — the difference between running on a laptop and not
running at all. Second, UMAP [@mcinnes2018umap] was measured to scale better than t-SNE
[@vandermaaten2008tsne]: approximately 77 seconds versus 5 minutes for 193,000 points with 45
m/z. Both default to every pixel, with an optional per-region subsample. On a synthetic
30-sample dataset of about one million pixels and 119 m/z, every step completed on a 24 GB
laptop; the slowest were UMAP (26 minutes), t-SNE and exact per-pixel clustering (under an
hour each), with a peak memory of 11.4 GB.

A third design choice concerns statistical validity rather than performance, and cuts the
other way from the pseudobulk testing described above. The pseudobulk module is used
everywhere a p- or q-value is reported, because treating individual pixels as independent
replicates would inflate significance. The ROC/AUC module, by contrast, deliberately uses raw
pixels rather than pseudobulk sub-clusters. This is not an inconsistency: AUC is a descriptive
measure of how separable two intensity distributions are, not a hypothesis test, so the
pseudo-replication concern that motivates pseudobulk testing for p-values does not apply to it
in the same way. Using raw pixels also answers the practically relevant question directly — how
well a single pixel's intensity would classify it — rather than answering it for an aggregated
sub-cluster instead. Beyond these three choices, the package builds on NumPy
[@harris2020numpy], pandas [@mckinney2010pandas], scikit-learn [@pedregosa2011scikit], SciPy
[@virtanen2020scipy], statsmodels [@seabold2010statsmodels], and Matplotlib
[@hunter2007matplotlib] for the remaining data handling, modeling, and figures.

# Research impact statement

`msi-stats` [@montano2026msistats] is a new release (v0.1.0) and has not yet been used in a
published study or by external groups, so realized impact cannot yet be claimed. Its near-term
research readiness is instead evidenced by concrete, reproducible signals rather than
aspirational ones. It is openly licensed (MIT) and installable with a single `pip`/`conda`
command. Its automated test suite combines unit tests for the core m/z parsing,
normalization and statistical functions with end-to-end tests that run every subcommand, and
`run-all`, in their dependency order against small synthetic datasets generated on the fly in
the acquisition software's export format; correctness therefore does not depend on access to
real, unpublished acquisition data, and a change that breaks the interaction between two steps
is caught even when no single function's behavior changed. The scalability results above were
measured, not assumed, before being adopted as defaults. Finally, MSI researchers are not
always programmers: the double-click launchers install the environment and run the complete
analysis without a terminal, and an optional Streamlit interface runs the per-pixel steps with
automatic dependency resolution, so the statistical rigor built into the package is not gated
behind command-line familiarity.

# AI usage disclosure

Part of the implementation, tests, and documentation were written with the assistance of
Claude Code (Anthropic). Every generated change was reviewed, tested against real and
synthetic data, and validated by the human author before being incorporated into the package.

# Acknowledgements

We thank the colleagues who provided feedback on the analysis workflow during its development.
This work received no dedicated funding.

# References
