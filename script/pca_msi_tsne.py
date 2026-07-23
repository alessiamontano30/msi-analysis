"""
t-SNE (embedding non lineare 2D) sui pixel dello stesso dataset MSI usato da
`pca_msi_analysis.py` — stessa matrice pixel x m/z, stessa normalizzazione (log2 +
auto-scaling), per confrontare la separazione tra regioni con un metodo non lineare invece
della sola PCA (che assume separazione lineare tra regioni).

Scala e fattibilita' (verificato su questa macchina prima di scrivere lo script): t-SNE di
scikit-learn (metodo 'barnes_hut') scala circa O(n log n), non O(n^2) come il clustering
gerarchico classico. Test di timing su dati sintetici a 45 dimensioni (stesse dimensioni di
questo dataset): n=12.000 -> 16s, n=40.000 -> 58s (~550 MB di picco RAM). Estrapolando a
~193.000 pixel: ~5 minuti, ~2.7 GB di RAM — fattibile per intero su questa macchina (24 GB).
Per questo, a differenza delle heatmap per-pixel, il default qui usa TUTTI i pixel, non un
sottocampione. E' comunque disponibile --max-points-per-region per un run piu' veloce
(sottocampionamento stratificato per regione, stesso approccio gia' usato per il rendering
dello score plot PCA in pca_msi_analysis.py).

Nota interpretativa: a differenza della PCA, le distanze nello spazio t-SNE non sono
direttamente proporzionali alle distanze nello spazio originale (t-SNE preserva soprattutto
la struttura di vicinato locale, non le distanze globali) — utile per vedere se i cluster
sono ben separati/compatti anche in modo non lineare, ma NON va usato per affermazioni
quantitative tipo "la regione X e' Y volte piu' lontana della regione Z" (per quello restano
valide le statistiche gia' fatte su PCA: ANOVA/Tukey HSD/MANOVA in pca_msi_analysis.py).

Uso:
    python3 pca_msi_tsne.py                                   # tutti i pixel (default)
    python3 pca_msi_tsne.py --max-points-per-region 4000       # sottocampione piu' veloce
    python3 pca_msi_tsne.py --perplexity 50
    python3 pca_msi_tsne.py --config msi_config.json            # su un campione diverso

Richiede: pandas, numpy, scikit-learn, matplotlib (oltre a pca_msi_analysis.py nella stessa
cartella, di cui riusa le funzioni senza modificarlo).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

from pca_msi_analysis import (
    REGION_PALETTE,
    build_pixel_dataset,
    preprocess,
    confidence_ellipse,
    load_run_config,
)


def stratified_subsample(
    combined: pd.DataFrame, max_points_per_region: int | None, seed: int
) -> np.ndarray:
    """Ritorna gli indici di riga da usare: tutti se max_points_per_region e' None,
    altrimenti un sottocampione casuale stratificato per regione (stesso criterio usato
    per il rendering dello score plot PCA)."""
    if max_points_per_region is None:
        return np.arange(len(combined))

    rng = np.random.default_rng(seed)
    chunks = []
    for region in combined["Region"].unique():
        idx = np.flatnonzero((combined["Region"] == region).to_numpy())
        if len(idx) > max_points_per_region:
            idx = rng.choice(idx, size=max_points_per_region, replace=False)
        chunks.append(idx)
    return np.sort(np.concatenate(chunks))


def plot_tsne(
    embedding: np.ndarray, regions: pd.Series, outdir: Path, perplexity: float, n_points: int
):
    region_labels = regions.unique().tolist()
    fig, ax = plt.subplots(figsize=(7.5, 6.5))

    for i, region in enumerate(region_labels):
        mask = regions.values == region
        x, y = embedding[mask, 0], embedding[mask, 1]
        color = REGION_PALETTE[i % len(REGION_PALETTE)]
        confidence_ellipse(ax, x, y, n_std=1.96, facecolor=color, alpha=0.15, edgecolor=color, linewidth=1.5)
        ax.scatter(x, y, s=4, alpha=0.35, color=color, label=f"{region} (n={mask.sum()})", linewidths=0)

    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title(
        f"t-SNE per regione (perplexity={perplexity:.0f}, n={n_points} pixel)\n"
        "ellissi solo come guida visiva — le distanze in questo spazio non sono lineari"
    )
    leg = ax.legend(markerscale=3, fontsize=8)
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "tsne_scatter.svg", dpi=200, bbox_inches="tight")
    plt.close(fig)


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
        help="Sottocampiona ogni regione a al massimo N pixel prima del t-SNE (piu' veloce). "
        "Default: None = usa tutti i pixel (fattibile, ~5 minuti su questo dataset).",
    )
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--learning-rate", type=str, default="auto")
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    base_dir = Path(args.basedir).resolve()
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = base_dir / outdir
    (outdir / "figures").mkdir(parents=True, exist_ok=True)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)

    cfg = load_run_config(args.config, base_dir)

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

    print(f"\n3) t-SNE (perplexity={args.perplexity}, max_iter={args.max_iter})...")
    t0 = time.time()
    tsne = TSNE(
        n_components=2,
        perplexity=args.perplexity,
        learning_rate=args.learning_rate,
        max_iter=args.max_iter,
        init="pca",
        random_state=args.seed,
        n_jobs=-1,
    )
    embedding = tsne.fit_transform(x_sub)
    print(f"   Fatto in {time.time() - t0:.1f}s")

    print("\n4) Salvataggio risultati...")
    out_df = pd.DataFrame(embedding, columns=["tsne1", "tsne2"])
    out_df["Region"] = regions_sub.values
    out_df["Spot"] = combined["Spot"].iloc[idx].reset_index(drop=True).values
    out_df.to_csv(outdir / "tables" / "tsne_embedding.csv", index=False)

    plot_tsne(embedding, regions_sub, outdir, args.perplexity, len(idx))

    print(f"\nFatto. Embedding: {outdir / 'tables' / 'tsne_embedding.csv'}")
    print(f"Grafico: {outdir / 'figures' / 'tsne_scatter.svg'}")


if __name__ == "__main__":
    main()
