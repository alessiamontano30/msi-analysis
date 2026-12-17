"""
Single entry point (`msi-stats`) dispatching to each pipeline step as a subcommand, e.g.:

    msi-stats analyze --config msi_config.json
    msi-stats heatmap --config msi_config.json
    msi-stats umap --config msi_config.json --n-neighbors 30

Each subcommand's own argparse parser (defined in its module) handles everything after the
subcommand name — this file only strips "msi-stats <command>" off sys.argv and calls that
module's main(), so `--help` on any subcommand shows its real, module-specific options.
"""

from __future__ import annotations

import sys

from . import (
    analysis,
    heatmap,
    heatmap_replicates,
    heatmap_replicates_clustered,
    tsne,
    umap_embedding,
    fdr,
    fdr_pseudobulk,
    region_markers,
    characterizing_analytes,
    characterizing_analytes_roc,
    sample_level,
    lipids,
    spatial,
    run_all,
)

# (command, function, one-line description shown by `msi-stats --help`), in the recommended order
_COMMANDS = [
    ("run-all", run_all.main,
     "Run the whole analysis on a folder of SCiLS exports (recommended)"),
    ("analyze", analysis.main,
     "PCA comparing the regions; groups the m/z (run it first)"),
    ("heatmap", heatmap.main, "Heatmap of the regions on the m/z"),
    ("heatmap-replicates", heatmap_replicates.main,
     "m/z x pixel heatmap, one column per pixel"),
    ("heatmap-replicates-clustered", heatmap_replicates_clustered.main,
     "Same, with exact hierarchical clustering of the pixels"),
    ("tsne", tsne.main, "t-SNE map of the pixels"),
    ("umap", umap_embedding.main, "UMAP map of the pixels"),
    ("fdr", fdr.main, "Per-m/z test between regions on pixels, with FDR (descriptive)"),
    ("fdr-pseudobulk", fdr_pseudobulk.main,
     "Same, on aggregated pseudo-replicates (descriptive)"),
    ("region-markers", region_markers.main, "Most characteristic m/z of each region"),
    ("characterizing-analytes", characterizing_analytes.main,
     "Final selection of the characterizing m/z"),
    ("characterizing-analytes-roc", characterizing_analytes_roc.main,
     "ROC curves and AUC of the characterizing m/z"),
    ("sample-level", sample_level.main,
     "Group comparison with one value per tissue (inferential)"),
    ("lipids", lipids.main, "Putative lipid annotation and lipid class profiles"),
    ("spatial", spatial.main,
     "Spatial analysis of imzML sections: ion maps, Moran's I, segmentation"),
]
COMMANDS = {name: func for name, func, _ in _COMMANDS}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help") or sys.argv[1] not in COMMANDS:
        print("Usage: msi-stats <command> [options]\n")
        print("Commands:")
        width = max(len(name) for name, _, _ in _COMMANDS)
        for name, _, description in _COMMANDS:
            print(f"  {name:<{width}}  {description}")
        print("\nRun 'msi-stats <command> --help' for a command's own options.")
        sys.exit(0 if len(sys.argv) >= 2 and sys.argv[1] in ("-h", "--help") else 1)

    command = sys.argv[1]
    # Rewrite sys.argv so the target module's own argparse parser sees a sane prog name
    # and only the arguments meant for it (everything after the subcommand).
    sys.argv = [f"msi-stats {command}"] + sys.argv[2:]
    COMMANDS[command]()


if __name__ == "__main__":
    main()
