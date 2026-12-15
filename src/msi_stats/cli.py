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

COMMANDS = {
    "analyze": analysis.main,
    "heatmap": heatmap.main,
    "heatmap-replicates": heatmap_replicates.main,
    "heatmap-replicates-clustered": heatmap_replicates_clustered.main,
    "tsne": tsne.main,
    "umap": umap_embedding.main,
    "fdr": fdr.main,
    "fdr-pseudobulk": fdr_pseudobulk.main,
    "region-markers": region_markers.main,
    "characterizing-analytes": characterizing_analytes.main,
    "characterizing-analytes-roc": characterizing_analytes_roc.main,
    "sample-level": sample_level.main,
    "lipids": lipids.main,
    "spatial": spatial.main,
    "run-all": run_all.main,
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help") or sys.argv[1] not in COMMANDS:
        print("Usage: msi-stats <command> [options]\n")
        print("Commands:")
        for name in COMMANDS:
            print(f"  {name}")
        print("\nRun 'msi-stats <command> --help' for a command's own options.")
        sys.exit(0 if len(sys.argv) >= 2 and sys.argv[1] in ("-h", "--help") else 1)

    command = sys.argv[1]
    # Rewrite sys.argv so the target module's own argparse parser sees a sane prog name
    # and only the arguments meant for it (everything after the subcommand).
    sys.argv = [f"msi-stats {command}"] + sys.argv[2:]
    COMMANDS[command]()


if __name__ == "__main__":
    main()
