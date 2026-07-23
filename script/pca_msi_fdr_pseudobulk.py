"""
Come `pca_msi_fdr.py`, ma testando le regioni su PSEUDO-REPLICHE invece che sui pixel grezzi.

Perche' serve: i pixel di una stessa regione NON sono osservazioni indipendenti — pixel
adiacenti condividono la stessa biologia locale (autocorrelazione spaziale). Trattare ~193.000
pixel come 193.000 replicati indipendenti (come fa `pca_msi_fdr.py`) e' pseudo-replicazione:
gonfia artificialmente la numerosita' del test, facendo collassare il p-value/q-value a 0 anche
per differenze biologicamente irrilevanti (verificato: TUTTI i 45 q-value di
`pca_msi_fdr.py` sono esattamente 0.0 in doppia precisione).

Soluzione standard in letteratura omics/spatial (analisi "pseudobulk"): invece del singolo
pixel, l'unita' statistica diventa un sotto-cluster di pixel simili entro la regione — qui i
50 mini-cluster per regione gia' calcolati con MiniBatchKMeans in `pca_heatmap_replicates.py`
(stessa impostazione, aggiornata da 40 a 50, gia' validata dal committente come "N ROI dentro
la ROI generale"). Per ciascuno dei 50 sotto-cluster per regione si calcola un solo valore
(mediana, come nelle heatmap, per coerenza con la metodologia gia' validata) per ciascun m/z:
il test per-analita (Kruskal-Wallis/ANOVA + FDR) confronta poi le 4 regioni su questi ~200
valori aggregati (50 per regione), non su 193.000 pixel — numerosita' molto piu' onesta,
p/q-value che tornano a variare davvero invece di saturare tutti a zero.

Uso:
    python3 pca_msi_fdr_pseudobulk.py
    python3 pca_msi_fdr_pseudobulk.py --n-clusters 50 --stat median
    python3 pca_msi_fdr_pseudobulk.py --test anova
    python3 pca_msi_fdr_pseudobulk.py --config msi_config.json

Richiede: pandas, numpy, scikit-learn, scipy, statsmodels, matplotlib (oltre a
pca_msi_analysis.py e pca_msi_fdr.py nella stessa cartella, di cui riusa le funzioni senza
modificarli).
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

from pca_msi_analysis import (
    build_pixel_dataset,
    preprocess,
    load_run_config,
)
from pca_msi_fdr import per_analyte_test, annotate_with_average, plot_fdr


def build_pseudobulk(
    scaled_df: pd.DataFrame, mz_cols: list[str], region_order: list[str], n_clusters: int, stat: str, seed: int = 0
) -> pd.DataFrame:
    agg_func = "median" if stat == "median" else "mean"
    rows = []
    for region in region_order:
        mask = (scaled_df["Region"] == region).to_numpy()
        x = scaled_df.loc[mask, mz_cols].to_numpy()

        k = max(2, min(n_clusters, mask.sum() // 50))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
            km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=10, batch_size=2048).fit(x)

        sub = pd.DataFrame(x, columns=mz_cols)
        sub["cluster"] = km.labels_
        pseudo = sub.groupby("cluster")[mz_cols].agg(agg_func).reset_index(drop=True)
        pseudo.insert(0, "Region", region)
        rows.append(pseudo)
        print(f"   {region}: {k} pseudo-repliche (mediana per sotto-cluster, MiniBatchKMeans)")

    return pd.concat(rows, ignore_index=True)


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
    parser.add_argument("--n-clusters", type=int, default=50, help="Pseudo-repliche (sotto-cluster) per regione")
    parser.add_argument(
        "--stat", choices=["median", "mean"], default="median",
        help="Statistica di aggregazione per sotto-cluster: 'median' (default, coerente con le heatmap) o 'mean'",
    )
    parser.add_argument("--test", choices=["kruskal", "anova"], default="kruskal")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--top-n", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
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

    scaled_df = pd.DataFrame(x_scaled, columns=mz_cols)
    scaled_df["Region"] = combined["Region"].values

    print(f"\n2) Costruzione pseudo-repliche ({args.n_clusters} sotto-cluster/regione, stat='{args.stat}')...")
    pseudobulk_df = build_pseudobulk(scaled_df, mz_cols, region_order, args.n_clusters, args.stat, args.seed)
    print(f"   Totale pseudo-repliche: {len(pseudobulk_df)} (invece di {len(scaled_df)} pixel grezzi)")
    pseudobulk_df.to_csv(outdir / "tables" / "fdr_pseudobulk_units.csv", index=False)

    print(f"\n3) Test per-analita tra {pseudobulk_df['Region'].nunique()} regioni "
          f"(test='{args.test}') su {len(mz_cols)} m/z, sulle pseudo-repliche...")
    df = per_analyte_test(pseudobulk_df, mz_cols, args.test)

    print(f"\n4) Correzione FDR (Benjamini-Hochberg, alpha={args.alpha})...")
    df = annotate_with_average(df, avg_df)
    n_sig = int(df["significant"].sum())
    print(f"   {n_sig}/{len(df)} analiti significativi a q < {args.alpha}")
    print(f"   q-value: min={df['q_value'].min():.3g}  max={df['q_value'].max():.3g}  "
          f"(su pca_msi_fdr.py, sui pixel grezzi, erano tutti 0.0 esatti)")

    out_path = outdir / "tables" / "fdr_pseudobulk_per_analyte.csv"
    df.to_csv(out_path, index=False)

    cols_to_print = ["mz", "statistic", "p_value", "q_value", "effect_size", "significant"]
    if "region_maggior_intensita_media" in df.columns:
        cols_to_print.append("region_maggior_intensita_media")
    print(f"\n--- Top {args.top_n} analiti per q-value (ora informativo, non tutto a 0) ---")
    print(df.sort_values("q_value")[cols_to_print].head(args.top_n).to_string(index=False))

    print("\n5) Generazione grafico...")
    out_name = "fdr_pseudobulk_per_analyte.svg"
    plot_fdr(df, args.alpha, args.test, outdir, out_name=out_name)

    print(f"\nFatto. Pseudo-repliche: {outdir / 'tables' / 'fdr_pseudobulk_units.csv'}")
    print(f"Tabella: {out_path}")
    print(f"Grafico: {outdir / 'figures' / out_name}")


if __name__ == "__main__":
    main()
