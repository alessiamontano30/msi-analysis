"""
Come `pca_heatmap_replicates.py`, ma con un vero clustering gerarchico ESATTO (non
approssimato) dei pixel entro ciascuna regione, invece dell'ordinamento per PC1 o del
sotto-clustering MiniBatchKMeans.

Perche' serve una libreria diversa: `scipy.cluster.hierarchy.linkage` chiama sempre
`pdist()` internamente, qualunque sia il metodo scelto (verificato leggendo il sorgente
scipy 1.15) — quindi richiede SEMPRE O(n^2) memoria. Per la regione piu' grande di questo
dataset (64.201 pixel) servirebbero oltre 30 GB solo per la matrice di distanze, ma questa
macchina ne ha 24 GB totali: non fattibile.

`fastcluster.linkage_vector` (pip install fastcluster) implementa invece un algoritmo che,
per i metodi Euclideo-riducibili 'single', 'centroid', 'median', 'ward', lavora direttamente
sui punti grezzi (non su una matrice di distanze precalcolata) e usa O(n*d) memoria invece di
O(n^2): testato su questi dati, restano poche centinaia di MB anche a 64.201 pixel, contro le
decine di GB di scipy. Il tempo resta O(n^2) (circa 100s per la regione da 64.201 pixel,
~4 minuti in totale per le 4 regioni), ma la costante e' piccola (implementazione C++).

Nota sul metodo: 'average' (usato in pca_heatmap.py per l'aggregazione per regione) NON ha un
algoritmo memory-saving equivalente in fastcluster — solo single/centroid/median/ward ce l'hanno.
Per un clustering ESATTO di tutti i pixel a questa scala, il default e' quindi 'ward'
(minimizza la varianza intra-cluster, Euclideo come l'auto-scaling gia' usato, standard in
letteratura omics/spettrometria) e non 'average'. E' un cambio di metodo deliberato rispetto
alle altre heatmap del progetto, necessario per la fattibilita' computazionale.

Uso:
    python3 pca_heatmap_replicates_clustered.py                  # ward (default)
    python3 pca_heatmap_replicates_clustered.py --method single  # altri metodi disponibili
    python3 pca_heatmap_replicates_clustered.py --method centroid
    python3 pca_heatmap_replicates_clustered.py --method median
    python3 pca_heatmap_replicates_clustered.py --config msi_config.json  # su un campione
                                                                            # diverso (vedi
                                                                            # msi_config.example.json)

Richiede: fastcluster, pandas, numpy, matplotlib, scipy (oltre a pca_msi_analysis.py e
pca_heatmap_replicates.py nella stessa cartella, di cui riusa le funzioni senza modificarli).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import fastcluster
from scipy.cluster.hierarchy import leaves_list

from pca_msi_analysis import (
    build_pixel_dataset,
    preprocess,
    load_run_config,
)
from pca_heatmap_replicates import plot_replicate_heatmap


def order_by_true_clustering(
    scaled_df: pd.DataFrame, mz_cols: list[str], method: str, region_order: list[str]
) -> np.ndarray:
    order_chunks = []
    for region in region_order:
        mask = (scaled_df["Region"] == region).to_numpy()
        idx = np.flatnonzero(mask)
        x = scaled_df.loc[mask, mz_cols].to_numpy()

        print(f"   {region}: clustering di {len(idx)} pixel (fastcluster, method='{method}')...")
        t0 = time.time()
        z = fastcluster.linkage_vector(x, method=method, metric="euclidean")
        leaf_order = leaves_list(z)
        order_chunks.append(idx[leaf_order])
        print(f"      fatto in {time.time() - t0:.1f}s")

    return np.concatenate(order_chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--basedir", type=str, default=".")
    parser.add_argument("--outdir", type=str, default="pca_output")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="JSON di configurazione (vedi msi_config.example.json) per riusare lo script su un "
        "campione diverso da questo pancreas. Senza --config, usa i default di questo campione.",
    )
    parser.add_argument("--method", choices=["ward", "single", "centroid", "median"], default="ward")
    parser.add_argument("--top-loadings", type=str, default="pca_output/tables/pca_loadings_top.csv")
    parser.add_argument("--n-top", type=int, default=15)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--figwidth", type=float, default=16.0)
    args = parser.parse_args()

    base_dir = Path(args.basedir).resolve()
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = base_dir / outdir
    (outdir / "figures").mkdir(parents=True, exist_ok=True)

    print("1) Lettura top analiti dal loading PCA (per evidenziazione)...")
    top_loadings = pd.read_csv(args.top_loadings).head(args.n_top)
    top_mz_set = set(f"{mz:.3f}" for mz in top_loadings["mz"].to_numpy())

    cfg = load_run_config(args.config, base_dir)
    region_order = list(cfg["region_files"].keys())

    print("\n2) Ricostruzione matrice pixel x m/z e normalizzazione (log2 + auto-scaling)...")
    combined, avg_df = build_pixel_dataset(
        cfg["region_files"], cfg["average_file"], base_dir,
        gap_da=cfg["mz_gap_da"], match_tol_da=cfg["mz_match_tol_da"],
    )
    mz_cols = [c for c in combined.columns if c not in ("Region", "Spot")]
    x_scaled, _, _ = preprocess(combined, mz_cols, pseudocount=cfg["pseudocount"])

    scaled_df = pd.DataFrame(x_scaled, columns=mz_cols)
    scaled_df["Region"] = combined["Region"].values
    scaled_df["Spot"] = combined["Spot"].values

    print(f"\n3) Clustering gerarchico ESATTO entro regione (fastcluster, method='{args.method}')...")
    t_total = time.time()
    order = order_by_true_clustering(scaled_df, mz_cols, args.method, region_order)
    print(f"   Totale: {time.time() - t_total:.1f}s")

    print("\n4) Generazione heatmap...")
    out_path = outdir / "figures" / f"heatmap_replicates_trueclust_{args.method}.svg"
    plot_replicate_heatmap(
        scaled_df,
        mz_cols,
        order,
        region_order,
        top_mz_set,
        args.n_top,
        f"clustering gerarchico esatto entro regione ({args.method}, fastcluster)",
        out_path,
        args.dpi,
        args.figwidth,
    )

    print("\nFatto.")


if __name__ == "__main__":
    main()
