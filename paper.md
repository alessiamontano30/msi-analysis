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
distinct the regions are, ranks the molecules by how strongly and how consistently they
differ between regions, and highlights the molecules that best characterize each region in an
easy-to-read plot. When several tissues per experimental condition are available, it also
tests whether the conditions differ, treating each tissue rather than each pixel as a
replicate. A single command, or a double-click launcher on Windows, macOS and Linux, runs the
whole analysis, so it can be used by researchers with or without a programming background.

# Statement of need

Researchers analyzing MSI data need to go from "these regions look different" to a defensible
answer about which molecular species differ, by how much, and how reliably. Three
methodological issues make this harder than it first appears. First, pixels are not
independent observations: the pixels of a tissue section share its biology and sample
preparation, so treating them as replicates in a hypothesis test is pseudo-replication, which
makes almost any difference significant [@squair2021pseudoreplication]. Aggregating pixels
into sub-clusters of the same section does not solve this: valid replicates are biological
ones, such as tissues, animals or patients. Second, when the regions are segments computed
from the same spectra, testing which m/z differ between them is circular ("double dipping")
and finds differences by construction. Third, a linear method like PCA and non-linear
embeddings like t-SNE [@vandermaaten2008tsne] or UMAP [@mcinnes2018umap] answer different
questions about region separation, and the effect-size threshold for calling an analyte
"characterizing" is easy to leave implicit.

`msi-stats` therefore keeps two questions apart. Within a section, it characterizes the
regions descriptively: analytes are ranked by effect size (log2 fold change and eta-squared,
with conventional thresholds for a "large effect" [@cohen1988statistical]), by how well their
intensity classifies single pixels (ROC AUC), and by Benjamini-Hochberg q-values
[@benjamini1995fdr] computed on pseudo-replicates, used as a ranking rather than as
inferential evidence; a "stepwise" mode records which threshold admitted each analyte instead
of silently applying a single cutoff. Between experimental conditions, it performs inference
with one observation per tissue, following the workflow of MetaboAnalyst
[@pang2024metaboanalyst]: ANOVA or t-tests with FDR correction, volcano plots, PCA with
PERMANOVA [@anderson2001permanova], and PLS-DA whose apparent separation is checked by
leave-one-out cross-validation and a permutation test. The package targets researchers and
core facilities who already define regions in dedicated acquisition software and need an
open, scriptable, and testable statistical layer on top of them, rather than a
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
Cardinal or the acquisition software: a single workflow, run directly on the acquisition
software's export, that keeps the descriptive characterization of regions within a section
separate from tissue-level inference between conditions; a "stepwise" effect-size threshold
that documents which magnitude criterion admitted each analyte; and a combined
dot-plot/ROC-AUC visualization of characterizing analytes, shown in
\autoref{fig:dotplot} and adapted from the marker-gene dot plot convention popularized for
single-cell data by Scanpy [@wolf2018scanpy], which to our knowledge has not previously been
applied to MSI analytes. Building a standalone Python package, rather than contributing to
Cardinal, lets `msi-stats` reuse the Python scientific stack its target users already work
in, and allowed the workflow to be designed around this two-level structure and an explicit
effect-size threshold from the outset. MetaboAnalyst provides the sample-level
statistics as a web service starting from a sample-by-feature table; `msi-stats` builds that
table directly from the acquisition software's export, runs it alongside the per-pixel
analysis, and draws the same characterizing-analyte dot plot at both levels.

![Characterizing-analyte dot plot on a synthetic four-region dataset (not real acquisition
data): dot color encodes each analyte's log2 fold change against the other regions, dot size
encodes its eta-squared effect size. Region 4 has no analyte passing the combined q-value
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
and modules that build on another (e.g. UMAP reusing the per-analyte test on the embedding
coordinates) do so through ordinary Python imports rather than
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

A third design choice concerns how statistics are reported. The per-pixel commands report
p- and q-values, but the documentation and the run summary present them as a ranking:
with pixels or pixel sub-clusters as units they are not calibrated (on pseudo-replicates they
depend on the chosen number of sub-clusters), and only `sample-level`, whose units are
tissues, is presented as inference. The ROC/AUC module deliberately uses raw pixels: AUC is a
descriptive measure of how separable two intensity distributions are, not a hypothesis test,
and on raw pixels it answers the practically relevant question directly, namely how well a
single pixel's intensity classifies it. Beyond these three choices, the package builds on NumPy
[@harris2020numpy], pandas [@mckinney2010pandas], scikit-learn [@pedregosa2011scikit], SciPy
[@virtanen2020scipy], statsmodels [@seabold2010statsmodels], and Matplotlib
[@hunter2007matplotlib] for the remaining data handling, modeling, and figures.

# Research impact statement

`msi-stats` [@montano2026msistats] is a recent release and has not yet been used in a
published study or by external groups, so realized impact cannot yet be claimed. It is in use
in the authors' ongoing MSI work, including a nine-section dataset from three experimental
groups. Its near-term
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
analysis without a terminal, so the statistical rigor built into the package is not gated
behind command-line familiarity.

# AI usage disclosure

Claude Code (Anthropic), with Claude Opus models (including Claude Opus 5.5), was used to
write part of the code, the tests, the documentation and the paper text, under the direction
of the human authors, who defined the scientific questions, the statistical methodology and
the design decisions. Every AI-assisted change was reviewed and edited by the authors, tested
with the automated test suite on synthetic data, and checked on real acquisition data before
being incorporated.

# Acknowledgements

We thank the colleagues who provided feedback on the analysis workflow during its development.
This work received no dedicated funding.

# References
