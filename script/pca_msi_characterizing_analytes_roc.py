"""
Curve ROC + AUC per gli analiti caratterizzanti gia' selezionati da
`pca_msi_characterizing_analytes.py` (in una qualunque delle sue modalita': soglia, stepwise o
top-N-per-regione) — per ciascun analita, quanto la sua intensita' (scalata, log2+auto-scaling)
discrimina la regione che meglio lo caratterizza ("best_region") dal resto ("one-vs-rest"),
pixel per pixel.

Perche' in aggiunta a log2FC e eta^2-H (gia' calcolati a monte): log2FC ed eta^2 misurano
l'entita' della differenza tra le MEDIANE/medie delle distribuzioni, ma non dicono direttamente
quanto bene un singolo valore di intensita' permetterebbe di classificare un pixel come
appartenente o no a quella regione — cioe' quanto le due distribuzioni (regione vs resto) si
sovrappongono. AUC=1.0 vuol dire separazione perfetta (nessuna sovrapposizione), AUC=0.5 vuol
dire nessun potere discriminante (le due distribuzioni sono indistinguibili sulla base di questo
solo analita). E' la stessa logica delle curve ROC per singolo marcatore in diagnostica clinica
(es. Scanpy/scikit-learn per marker genici).

A differenza del test statistico di significativita' (pca_msi_fdr_pseudobulk.py), qui si usano
i PIXEL GREZZI, non le pseudo-repliche: l'AUC e' una misura descrittiva di separabilita', non un
test d'ipotesi, quindi il problema di pseudo-replicazione (che gonfia artificialmente la
significativita' di un test) non si applica allo stesso modo — anzi, la domanda pratica ("quanto
bene classificherei UN pixel guardando questo m/z") riguarda proprio i singoli pixel, non i
sotto-cluster aggregati.

Uso:
    python3 pca_msi_characterizing_analytes_roc.py
    python3 pca_msi_characterizing_analytes_roc.py --analytes-table pca_output/tables/characterizing_analytes_threshold.csv
    python3 pca_msi_characterizing_analytes_roc.py --config msi_config.json

Richiede: pandas, numpy, scikit-learn, matplotlib (oltre a pca_msi_analysis.py nella stessa
cartella, di cui riusa le funzioni senza modificarla). Va lanciato DOPO
pca_msi_characterizing_analytes.py (legge il suo CSV di output, non lo ricalcola).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

from pca_msi_analysis import (
    REGION_PALETTE,
    build_pixel_dataset,
    preprocess,
    load_run_config,
)

INK = "#0b0b0b"
MUTED = "#898781"


def compute_roc_curves(
    x_scaled: np.ndarray, mz_cols: list[str], regions: pd.Series, selected_df: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """Per ciascun analita selezionato, ROC one-vs-rest (best_region vs il resto) sui pixel
    grezzi. Ritorna (tabella riassuntiva con AUC, dict {(mz, best_region): (fpr, tpr)})."""
    rows = []
    curves = {}
    for row in selected_df.itertuples():
        mz_key = f"{row.mz:.3f}"
        col_idx = mz_cols.index(mz_key)
        scores = x_scaled[:, col_idx]
        labels = (regions.values == row.best_region).astype(int)

        fpr, tpr, _ = roc_curve(labels, scores)
        auc = roc_auc_score(labels, scores)

        rows.append({
            "mz": row.mz, "best_region": row.best_region, "auc": auc,
            "n_pos": int(labels.sum()), "n_neg": int((1 - labels).sum()),
        })
        curves[(mz_key, row.best_region)] = (fpr, tpr)

    summary = pd.DataFrame(rows).sort_values("auc", ascending=False).reset_index(drop=True)
    return summary, curves


def plot_roc_by_region(
    summary: pd.DataFrame, curves: dict, region_order: list[str], outdir: Path
):
    regions_present = [r for r in region_order if r in summary["best_region"].unique()]
    n = len(regions_present)
    n_cols = min(n, 3)
    n_rows = math.ceil(n / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 4.0 * n_rows), squeeze=False)
    axes_flat = axes.flatten()

    for i, region in enumerate(regions_present):
        ax = axes_flat[i]
        color = REGION_PALETTE[region_order.index(region) % len(REGION_PALETTE)]
        sub = summary[summary["best_region"] == region].sort_values("auc", ascending=False)

        for j, row in enumerate(sub.itertuples()):
            fpr, tpr = curves[(f"{row.mz:.3f}", region)]
            alpha = 0.9 - 0.5 * (j / max(len(sub) - 1, 1))
            ax.plot(fpr, tpr, color=color, alpha=alpha, linewidth=1.3,
                     label=f"{row.mz:.3f} (AUC={row.auc:.2f})")

        ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=0.8)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("Falsi positivi", color=INK, fontsize=8)
        ax.set_ylabel("Veri positivi", color=INK, fontsize=8)
        ax.set_title(f"{region} (n={len(sub)} analiti)", color=INK, fontsize=9)
        ax.tick_params(colors=MUTED, labelsize=7)
        ax.legend(fontsize=6, loc="lower right", frameon=False)

    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.suptitle(
        "ROC one-vs-rest per analita caratterizzante (best_region vs resto, pixel grezzi)",
        color=INK, fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "characterizing_analytes_roc.svg", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--basedir", type=str, default=".")
    parser.add_argument("--outdir", type=str, default="pca_output")
    parser.add_argument(
        "--config", type=str, default=None,
        help="JSON di configurazione (vedi msi_config.example.json), solo per ricavare l'ordine delle "
        "regioni e ricostruire la matrice pixel x m/z; l'elenco di analiti selezionati resta quello "
        "gia' calcolato da pca_msi_characterizing_analytes.py.",
    )
    parser.add_argument(
        "--analytes-table", type=str, default="pca_output/tables/characterizing_analytes_stepwise.csv",
        help="CSV prodotto da pca_msi_characterizing_analytes.py (qualunque modalita': threshold, "
        "stepwise o top-N-per-regione — servono solo le colonne 'mz' e 'best_region').",
    )
    args = parser.parse_args()

    base_dir = Path(args.basedir).resolve()
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = base_dir / outdir
    (outdir / "figures").mkdir(parents=True, exist_ok=True)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)

    cfg = load_run_config(args.config, base_dir)
    region_order = list(cfg["region_files"].keys())

    analytes_path = Path(args.analytes_table)
    if not analytes_path.is_absolute():
        analytes_path = base_dir / analytes_path
    print(f"1) Lettura {analytes_path.name} (analiti caratterizzanti gia' selezionati)...")
    selected_df = pd.read_csv(analytes_path)
    print(f"   {len(selected_df)} analiti letti")

    print("\n2) Ricostruzione matrice pixel x m/z e normalizzazione (log2 + auto-scaling)...")
    combined, _ = build_pixel_dataset(
        cfg["region_files"], cfg["average_file"], base_dir,
        gap_da=cfg["mz_gap_da"], match_tol_da=cfg["mz_match_tol_da"],
    )
    mz_cols = [c for c in combined.columns if c not in ("Region", "Spot")]
    x_scaled, _, _ = preprocess(combined, mz_cols, pseudocount=cfg["pseudocount"])

    print(f"\n3) Calcolo ROC/AUC one-vs-rest per {len(selected_df)} analiti, su {len(combined)} pixel grezzi...")
    summary, curves = compute_roc_curves(x_scaled, mz_cols, combined["Region"], selected_df)

    out_path = outdir / "tables" / "characterizing_analytes_roc_auc.csv"
    summary.to_csv(out_path, index=False)

    print("\n--- AUC per regione (ordinate per AUC decrescente) ---")
    for region in region_order:
        sub = summary[summary["best_region"] == region]
        if sub.empty:
            continue
        print(f"\n{region} (n={len(sub)}, AUC media={sub['auc'].mean():.3f}):")
        print(sub[["mz", "auc", "n_pos", "n_neg"]].to_string(index=False))

    print("\n4) Generazione grafico ROC...")
    plot_roc_by_region(summary, curves, region_order, outdir)

    print(f"\nFatto. Tabella: {out_path}")
    print(f"Grafico: {outdir / 'figures' / 'characterizing_analytes_roc.svg'}")


if __name__ == "__main__":
    main()
