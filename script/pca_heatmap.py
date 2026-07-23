"""
Heatmap comparativa tra regioni per gli analiti (m/z) del metodo con raggruppamento
variabile (`pca_msi_analysis.py`, 45 m/z reali, gruppi validati contro il file average).

Di default mappa TUTTI e 45 gli m/z (non solo il sottoinsieme dei top loading PCA):
un sottoinsieme piccolo e selezionato (es. i soli top-15 per loading PC1/PC2) puo'
distorcere il clustering delle regioni, perche' poche righe "anomale" dominano la
distanza tra colonne. Con tutti i 45 m/z il clustering delle regioni (colonne) e'
molto piu' robusto e coerente con il test statistico rigoroso gia' fatto sulla PCA
(Tukey HSD sui punteggi, vedi pca_output/tables/tukey_posthoc_per_PC.csv).

I 15 analiti gia' individuati come top loading PCA (pca_output/tables/pca_loadings_top.csv)
vengono comunque evidenziati (etichetta rossa e in grassetto sull'asse m/z), per mantenere
il collegamento visivo con il loading plot senza perdere il quadro completo.

Valori mostrati: MEDIANA (non media), per regione, dell'intensita' autoscalata (z-score dopo
log2) — stessa scala usata per la PCA. La mediana e' preferita alla media perche' piu' robusta
ai pixel anomali (rumore, bordi del tessuto, saturazioni): verificato sui dati che la skewness
post log2+autoscaling resta alta per diversi m/z (fino a ~2.4) e che per alcune celle
media/mediana divergono abbastanza da cambiare segno (es. m/z 501.046 in R4: media=-0.23,
mediana=+0.01). Clustering gerarchico (average linkage, distanza euclidea, coerente con
l'autoscaling) su righe (analiti) e colonne (regioni).

Uso:
    python3 pca_heatmap.py                       # tutti i 45 m/z (default, campione pancreas)
    python3 pca_heatmap.py --mode top --n-top 15  # solo i top loading PCA (vista precedente)
    python3 pca_heatmap.py --config msi_config.json  # su un campione diverso (vedi
                                                       # msi_config.example.json)

Richiede: pandas, numpy, matplotlib, seaborn (oltre a pca_msi_analysis.py nella stessa cartella).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

from pca_msi_analysis import (
    REGION_PALETTE,
    build_pixel_dataset,
    preprocess,
    load_run_config,
)

# Diverging pair blu<->rosso con midpoint grigio neutro (palette dataviz di riferimento)
DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#2a78d6", "#f0efec", "#e34948"], N=256
)

INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--basedir", type=str, default=".", help="Cartella contenente i file CSV originali")
    parser.add_argument("--outdir", type=str, default="pca_output", help="Cartella di output (stessa del metodo PCA)")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="JSON di configurazione (vedi msi_config.example.json) per riusare lo script su un "
        "campione diverso da questo pancreas. Senza --config, usa i default di questo campione.",
    )
    parser.add_argument(
        "--mode",
        choices=["all", "top"],
        default="all",
        help="'all' = tutti i 45 m/z (default, consigliato per il clustering delle regioni); "
        "'top' = solo i top-N analiti dal loading PCA (vista focalizzata, meno robusta per il clustering)",
    )
    parser.add_argument(
        "--top-loadings",
        type=str,
        default="pca_output/tables/pca_loadings_top.csv",
        help="CSV con i top analiti dal loading PCA (colonna 'mz'), gia' generato da pca_msi_analysis.py. "
        "Usato per selezionare le righe in modalita' 'top', e per evidenziarle in modalita' 'all'.",
    )
    parser.add_argument("--n-top", type=int, default=15, help="Quanti analiti evidenziare/selezionare, in ordine di magnitudine")
    parser.add_argument("--no-cluster-cols", action="store_true", help="Non clusterizzare le regioni: mantieni l'ordine originale")
    parser.add_argument(
        "--stat",
        choices=["median", "mean"],
        default="median",
        help="Statistica di aggregazione per regione: 'median' (default, robusta agli outlier) o 'mean'",
    )
    args = parser.parse_args()

    base_dir = Path(args.basedir).resolve()
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = base_dir / outdir
    (outdir / "figures").mkdir(parents=True, exist_ok=True)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)

    print("1) Lettura top analiti dal loading PCA (per selezione e/o evidenziazione)...")
    top_loadings = pd.read_csv(args.top_loadings).head(args.n_top)
    top_mz_set = set(f"{mz:.3f}" for mz in top_loadings["mz"].to_numpy())
    print(f"   {len(top_mz_set)} analiti nel loading PCA (da {args.top_loadings})")

    cfg = load_run_config(args.config, base_dir)

    print("\n2) Ricostruzione matrice pixel x m/z e normalizzazione (log2 + auto-scaling)...")
    combined, avg_df = build_pixel_dataset(
        cfg["region_files"], cfg["average_file"], base_dir,
        gap_da=cfg["mz_gap_da"], match_tol_da=cfg["mz_match_tol_da"],
    )
    mz_cols = [c for c in combined.columns if c not in ("Region", "Spot")]
    x_scaled, _, _ = preprocess(combined, mz_cols, pseudocount=cfg["pseudocount"])

    scaled_df = pd.DataFrame(x_scaled, columns=mz_cols)
    scaled_df["Region"] = combined["Region"].values

    if args.mode == "top":
        mz_col_names = [c for c in mz_cols if c in top_mz_set]
        # mantieni l'ordine di magnitudine del file dei loading
        order = [f"{mz:.3f}" for mz in top_loadings["mz"].to_numpy()]
        mz_col_names = [c for c in order if c in mz_col_names]
        title_suffix = f"top {len(mz_col_names)} analiti PCA"
        out_name = "heatmap_top_loadings.svg"
    else:
        mz_col_names = mz_cols  # tutti i 45 m/z reali
        title_suffix = f"tutti i {len(mz_col_names)} m/z"
        out_name = "heatmap_all_mz.svg"

    print(f"\n3) Calcolo {args.stat} per regione (z-score) — modalita' '{args.mode}': {len(mz_col_names)} analiti...")
    agg_func = "median" if args.stat == "median" else "mean"
    region_means = scaled_df.groupby("Region")[mz_col_names].agg(agg_func).T  # righe = m/z, colonne = regioni
    region_means.index.name = "mz"
    data_out_name = "heatmap_data_all.csv" if args.mode == "all" else "heatmap_data_top.csv"
    region_means.to_csv(outdir / "tables" / data_out_name)
    if args.mode == "top":
        print(region_means.round(3).to_string())
    else:
        print(region_means.round(3).head(10).to_string(), "\n   ... (troncato, vedi CSV per tutte le righe)")

    print("\n4) Generazione heatmap con clustering gerarchico...")
    vmax = np.abs(region_means.to_numpy()).max()
    plt.rcParams["font.family"] = "sans-serif"

    # stessa palette usata nello score plot PCA, per riconoscere a colpo d'occhio i 4 cluster
    region_colors = dict(zip(cfg["region_files"].keys(), REGION_PALETTE))
    col_colors = pd.Series(
        [region_colors[r] for r in region_means.columns], index=region_means.columns, name="Regione"
    )

    n_rows = len(mz_col_names)
    row_h = 0.42 if args.mode == "top" else 0.22
    annot = n_rows <= 20  # con 45 righe le celle sono troppo piccole per annotare leggibilmente

    g = sns.clustermap(
        region_means,
        cmap=DIVERGING_CMAP,
        vmin=-vmax,
        vmax=vmax,
        center=0,
        col_cluster=not args.no_cluster_cols,
        row_cluster=True,
        method="average",
        metric="euclidean",
        annot=annot,
        fmt=".2f",
        annot_kws={"fontsize": 8, "color": INK},
        linewidths=1.2,
        linecolor=SURFACE,
        figsize=(6.5, row_h * n_rows + 3.0),
        cbar_kws={"label": f"{args.stat} z-score (log2 + auto-scaling)", "orientation": "horizontal"},
        cbar_pos=(0.32, 0.975, 0.4, 0.015),
        dendrogram_ratio=(0.18, 0.10),
        col_colors=col_colors,
    )
    g.ax_heatmap.set_xlabel("Regione", color=INK)
    g.ax_heatmap.set_ylabel("m/z", color=INK)
    g.ax_heatmap.tick_params(colors=MUTED)
    plt.setp(g.ax_heatmap.get_xticklabels(), color=INK, fontsize=9)

    # evidenzia (rosso, grassetto) gli m/z gia' individuati come top loading PCA
    ytick_labels = [t.get_text() for t in g.ax_heatmap.get_yticklabels()]
    plt.setp(g.ax_heatmap.get_yticklabels(), rotation=0, fontsize=9)
    for label in g.ax_heatmap.get_yticklabels():
        if label.get_text() in top_mz_set:
            label.set_color("#e34948")
            label.set_fontweight("bold")
        else:
            label.set_color(INK)

    g.ax_cbar.tick_params(labelsize=7, colors=MUTED)
    g.ax_cbar.xaxis.label.set_color(INK)
    g.ax_cbar.xaxis.label.set_size(8)
    g.ax_col_colors.set_ylabel("cluster", color=INK, fontsize=8, rotation=0, ha="right", va="center")

    legend_handles = [
        plt.Line2D([0], [0], marker="s", linestyle="", markersize=10, markerfacecolor=color, markeredgecolor="none")
        for color in region_colors.values()
    ]
    if args.mode == "all":
        legend_handles.append(
            plt.Line2D([0], [0], marker="", linestyle="", label="")
        )
        legend_handles.append(
            plt.Line2D([0], [0], marker="s", linestyle="", markersize=10, markerfacecolor="#e34948", markeredgecolor="none")
        )
    legend_labels = list(region_colors.keys()) + (["", f"top {args.n_top} loading PCA"] if args.mode == "all" else [])
    g.figure.legend(
        legend_handles,
        legend_labels,
        title="Cluster (regione)",
        loc="upper left",
        bbox_to_anchor=(1.0, 0.92),
        frameon=False,
        fontsize=8,
        title_fontsize=9,
        labelcolor=INK,
    )

    g.figure.suptitle(
        f"Heatmap per regione — {title_suffix} (clustering gerarchico)",
        y=1.05 if args.mode == "all" else 1.08,
        color=INK,
    )

    out_path = outdir / "figures" / out_name
    g.figure.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(g.figure)

    print(f"\nFatto. Heatmap salvata in: {out_path}")
    print(f"Dati sottostanti salvati in: {outdir / 'tables' / data_out_name}")


if __name__ == "__main__":
    main()
