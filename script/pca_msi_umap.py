"""
UMAP (embedding non lineare 2D) sui pixel dello stesso dataset MSI usato da
`pca_msi_analysis.py` — stessa matrice pixel x m/z, stessa normalizzazione (log2 +
auto-scaling), con statistiche associate per quantificare la qualita' dell'embedding e la
separazione tra regioni al suo interno.

Perche' in aggiunta a `pca_msi_tsne.py`: UMAP e t-SNE sono entrambi metodi non lineari, ma
UMAP preserva meglio la struttura globale (distanze relative tra cluster, non solo il
vicinato locale) ed e' molto piu' scalabile. Verificato empiricamente su questa macchina
prima di scrivere lo script, su dati sintetici a 45 dimensioni (stesse dimensioni di questo
dataset): n=100.000 -> 41s, n=193.000 (l'intero dataset) -> 77s, ~2.7 GB di picco RAM. Per
questo, a differenza di t-SNE (~5 minuti gia' al limite), qui il default usa SEMPRE tutti i
pixel senza bisogno di sottocampionare per la fattibilita' del fit stesso.

Nota interpretativa (stessa cautela gia' documentata per t-SNE): le distanze nello spazio
UMAP non sono direttamente proporzionali alle distanze nello spazio originale — utile per
ispezionare visivamente compattezza/separazione dei cluster, ma per affermazioni quantitative
del tipo "la regione X e' Y volte piu' lontana della regione Z" restano valide le statistiche
gia' fatte su PCA (ANOVA/Tukey HSD/MANOVA in pca_msi_analysis.py).

Statistiche associate calcolate qui (a differenza di pca_msi_tsne.py, che e' solo
visualizzazione):
1. Trustworthiness (sklearn.manifold.trustworthiness): quanto l'embedding 2D e' fedele al
   vicinato locale nello spazio originale a 45 dimensioni (1.0 = nessuna falsa vicinanza
   introdotta dalla proiezione). E' una diagnostica sulla PROIEZIONE, non sulle regioni.
   Richiede una matrice di distanze O(n^2) — calcolata quindi su un sottocampione
   (--stats-sample-size, default 5000 pixel), non sull'intero dataset.
2. Silhouette score (sklearn.metrics.silhouette_score/silhouette_samples): quanto le regioni
   appaiono compatte e separate NELLO SPAZIO UMAP 2D — anche questo su sottocampione per lo
   stesso motivo O(n^2). Riportato un valore medio globale e uno per regione.
3. Test di separazione tra regioni sulle coordinate UMAP1/UMAP2, con FDR e effect size: stesso
   framework Kruskal-Wallis/ANOVA + Benjamini-Hochberg + eta^2-H gia' validato in
   `pca_msi_fdr.py` (funzione `per_analyte_test`, riusata invariata trattando umap1/umap2 come
   se fossero due "analiti"), ma applicato a PSEUDO-REPLICHE (sotto-cluster MiniBatchKMeans
   per regione via `build_pseudobulk`, riusata invariata da `pca_msi_fdr_pseudobulk.py`) invece
   che ai pixel grezzi. Motivo: sui pixel grezzi il p/q-value satura a 0 per pseudo-
   replicazione (stesso fenomeno gia' documentato e risolto per il test per-analita sui m/z)
   — qui si applica direttamente la versione gia' onesta fin dall'inizio.

Uso:
    python3 pca_msi_umap.py                                   # tutti i pixel (default)
    python3 pca_msi_umap.py --n-neighbors 30 --min-dist 0.3
    python3 pca_msi_umap.py --max-points-per-region 4000       # sottocampione piu' veloce
    python3 pca_msi_umap.py --config msi_config.json           # su un campione diverso

Richiede: pandas, numpy, scikit-learn, scipy, statsmodels, matplotlib, umap-learn (oltre a
pca_msi_analysis.py, pca_msi_tsne.py, pca_msi_fdr.py e pca_msi_fdr_pseudobulk.py nella stessa
cartella, di cui riusa le funzioni senza modificarle).
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import trustworthiness
from sklearn.metrics import silhouette_score, silhouette_samples
import umap

from pca_msi_analysis import (
    REGION_PALETTE,
    build_pixel_dataset,
    preprocess,
    confidence_ellipse,
    load_run_config,
)
from pca_msi_tsne import stratified_subsample
from pca_msi_fdr import per_analyte_test
from pca_msi_fdr_pseudobulk import build_pseudobulk


def plot_umap(
    embedding: np.ndarray, regions: pd.Series, outdir: Path, n_neighbors: int, min_dist: float, n_points: int
):
    region_labels = regions.unique().tolist()
    fig, ax = plt.subplots(figsize=(7.5, 6.5))

    for i, region in enumerate(region_labels):
        mask = regions.values == region
        x, y = embedding[mask, 0], embedding[mask, 1]
        color = REGION_PALETTE[i % len(REGION_PALETTE)]
        confidence_ellipse(ax, x, y, n_std=1.96, facecolor=color, alpha=0.15, edgecolor=color, linewidth=1.5)
        ax.scatter(x, y, s=4, alpha=0.35, color=color, label=f"{region} (n={mask.sum()})", linewidths=0)

    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title(
        f"UMAP per regione (n_neighbors={n_neighbors}, min_dist={min_dist:.2f}, n={n_points} pixel)\n"
        "ellissi solo come guida visiva — le distanze in questo spazio non sono lineari"
    )
    leg = ax.legend(markerscale=3, fontsize=8)
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "umap_scatter.svg", dpi=200, bbox_inches="tight")
    plt.close(fig)


def embedding_quality_metrics(
    x_scaled: np.ndarray, embedding: np.ndarray, regions: pd.Series, n_neighbors: int,
    sample_size: int, seed: int,
) -> tuple[dict, pd.DataFrame]:
    """Trustworthiness della proiezione + silhouette globale/per-regione, su un
    sottocampione (entrambe le metriche richiedono una matrice di distanze O(n^2))."""
    rng = np.random.default_rng(seed)
    n = len(embedding)
    sub_idx = rng.choice(n, size=min(sample_size, n), replace=False)

    tw = trustworthiness(x_scaled[sub_idx], embedding[sub_idx], n_neighbors=n_neighbors)

    sil_samples = silhouette_samples(embedding[sub_idx], regions.iloc[sub_idx])
    sil_global = float(np.mean(sil_samples))
    sil_by_region = (
        pd.DataFrame({"Region": regions.iloc[sub_idx].values, "silhouette": sil_samples})
        .groupby("Region")["silhouette"].mean()
        .reset_index()
    )

    summary = {
        "n_stats_samples": len(sub_idx),
        "trustworthiness": tw,
        "silhouette_global": sil_global,
    }
    return summary, sil_by_region


def region_separation_test(
    embedding: np.ndarray, regions: pd.Series, region_order: list[str], n_clusters: int,
    stat: str, test: str, alpha: float, seed: int,
) -> pd.DataFrame:
    """Test Kruskal-Wallis/ANOVA + FDR + effect size su umap1/umap2, su pseudo-repliche
    (sotto-cluster MiniBatchKMeans per regione) invece che sui pixel grezzi — stesso
    ragionamento anti-pseudoreplicazione gia' validato in pca_msi_fdr_pseudobulk.py."""
    # per_analyte_test/build_pseudobulk vengono da pca_msi_fdr(_pseudobulk).py, pensati per
    # colonne m/z: la colonna "mz" del risultato viene convertita a float, quindi le colonne
    # qui devono avere nomi numerici ("1"/"2") invece di "umap1"/"umap2"; rimappati alla fine.
    axis_names = {1.0: "umap1", 2.0: "umap2"}
    umap_df = pd.DataFrame(embedding, columns=["1", "2"])
    umap_df["Region"] = regions.values

    pseudobulk_df = build_pseudobulk(umap_df, ["1", "2"], region_order, n_clusters, stat, seed)
    df = per_analyte_test(pseudobulk_df, ["1", "2"], test)
    df = df.rename(columns={"mz": "axis"})
    df["axis"] = df["axis"].map(axis_names)
    return df.sort_values("axis").reset_index(drop=True)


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
    parser.add_argument(
        "--max-points-per-region",
        type=int,
        default=None,
        help="Sottocampiona ogni regione a al massimo N pixel prima di UMAP. "
        "Default: None = usa tutti i pixel (fattibile, ~1-2 minuti su questo dataset).",
    )
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--min-dist", type=float, default=0.1)
    parser.add_argument("--metric", type=str, default="euclidean")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--stats-sample-size", type=int, default=5000,
        help="Numero di pixel sottocampionati per trustworthiness e silhouette (metriche O(n^2))",
    )
    parser.add_argument(
        "--n-clusters", type=int, default=50,
        help="Pseudo-repliche (sotto-cluster MiniBatchKMeans) per regione, per il test di separazione",
    )
    parser.add_argument(
        "--pseudobulk-stat", choices=["median", "mean"], default="median",
        help="Statistica di aggregazione per sotto-cluster nel test di separazione",
    )
    parser.add_argument("--test", choices=["kruskal", "anova"], default="kruskal")
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    base_dir = Path(args.basedir).resolve()
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = base_dir / outdir
    (outdir / "figures").mkdir(parents=True, exist_ok=True)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)

    cfg = load_run_config(args.config, base_dir)
    region_order = list(cfg["region_files"].keys())

    print("1) Ricostruzione matrice pixel x m/z e normalizzazione (log2 + auto-scaling)...")
    combined, avg_df = build_pixel_dataset(
        cfg["region_files"], cfg["average_file"], base_dir,
        gap_da=cfg["mz_gap_da"], match_tol_da=cfg["mz_match_tol_da"],
    )
    mz_cols = [c for c in combined.columns if c not in ("Region", "Spot")]
    x_scaled, _, _ = preprocess(combined, mz_cols, pseudocount=cfg["pseudocount"])

    print("\n2) Selezione pixel...")
    idx = stratified_subsample(combined, args.max_points_per_region, args.seed)
    x_sub = x_scaled[idx]
    regions_sub = combined["Region"].iloc[idx].reset_index(drop=True)
    print(f"   {len(idx)} pixel selezionati su {len(combined)} totali "
          f"({'tutti' if args.max_points_per_region is None else f'max {args.max_points_per_region}/regione'})")

    print(f"\n3) UMAP (n_neighbors={args.n_neighbors}, min_dist={args.min_dist}, metric='{args.metric}')...")
    t0 = time.time()
    with warnings.catch_warnings():
        # random_state fissato per riproducibilita' -> umap-learn forza n_jobs=1 e lo segnala
        # con un UserWarning; e' il comportamento voluto, non un problema (vedi memoria di
        # progetto sui warning innocui gia' documentati per PCA/KMeans su questa macchina).
        warnings.filterwarnings("ignore", category=UserWarning, module="umap")
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=args.n_neighbors,
            min_dist=args.min_dist,
            metric=args.metric,
            random_state=args.seed,
            n_jobs=1,
        )
        embedding = reducer.fit_transform(x_sub)
    print(f"   Fatto in {time.time() - t0:.1f}s")

    print("\n4) Salvataggio embedding...")
    out_df = pd.DataFrame(embedding, columns=["umap1", "umap2"])
    out_df["Region"] = regions_sub.values
    out_df["Spot"] = combined["Spot"].iloc[idx].reset_index(drop=True).values
    out_df.to_csv(outdir / "tables" / "umap_embedding.csv", index=False)

    plot_umap(embedding, regions_sub, outdir, args.n_neighbors, args.min_dist, len(idx))

    print(f"\n5) Statistiche di qualita' dell'embedding (trustworthiness + silhouette, "
          f"su sottocampione di {args.stats_sample_size} pixel)...")
    quality_summary, sil_by_region = embedding_quality_metrics(
        x_sub, embedding, regions_sub, args.n_neighbors, args.stats_sample_size, args.seed,
    )
    print(f"   trustworthiness = {quality_summary['trustworthiness']:.3f} (1.0 = proiezione "
          f"perfettamente fedele al vicinato originale)")
    print(f"   silhouette globale = {quality_summary['silhouette_global']:.3f} "
          f"(vicino a +1 = regioni compatte e ben separate nello spazio UMAP)")
    print(sil_by_region.to_string(index=False))
    pd.DataFrame([quality_summary]).to_csv(outdir / "tables" / "umap_quality_metrics.csv", index=False)
    sil_by_region.to_csv(outdir / "tables" / "umap_silhouette_by_region.csv", index=False)

    print(f"\n6) Test di separazione tra regioni su UMAP1/UMAP2 ({args.n_clusters} "
          f"pseudo-repliche/regione, test='{args.test}')...")
    sep_df = region_separation_test(
        embedding, regions_sub, region_order, args.n_clusters, args.pseudobulk_stat,
        args.test, args.alpha, args.seed,
    )
    sep_df.to_csv(outdir / "tables" / "umap_region_separation.csv", index=False)
    print(sep_df.to_string(index=False))

    print(f"\nFatto. Embedding: {outdir / 'tables' / 'umap_embedding.csv'}")
    print(f"Grafico: {outdir / 'figures' / 'umap_scatter.svg'}")
    print(f"Metriche di qualita': {outdir / 'tables' / 'umap_quality_metrics.csv'}")
    print(f"Separazione tra regioni: {outdir / 'tables' / 'umap_region_separation.csv'}")


if __name__ == "__main__":
    main()
