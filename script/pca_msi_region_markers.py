"""
Top analiti (m/z) caratteristici per ciascuna regione: per ogni regione, quali m/z hanno
intensita' media molto piu' alta li' che nelle altre regioni messe insieme — non solo "il
massimo tra 4 valori", ma quanto sono specifici di quella regione.

Usa le intensita' medie per regione gia' presenti nel file average (reg seg tutte_average.csv,
la stessa fonte usata da pca_msi_analysis.py per 'region_maggior_intensita_media' nei
loading), non le matrici pixel x m/z grezze: molto piu' veloce, non serve rileggere i CSV
enormi per regione, perche' qui basta la media gia' precalcolata da SCiLS.

Metrica di specificita': log2 fold change tra l'intensita' media della regione e la MEDIA
delle altre regioni: log2fc = log2( (avg_regione + pseudocount) / (media(avg_altre) +
pseudocount) ). Un valore alto vuol dire che l'analita' e' molto piu' intenso in quella
regione che nelle altre messe insieme — diverso (piu' severo) del semplice "e' il massimo tra
i 4 valori", che puo' verificarsi anche con differenze minime tra regioni.

Per il rigore statistico (p/q-value, effect size) di un singolo m/z, incrociare con
pca_output/tables/fdr_per_analyte.csv (pca_msi_fdr.py) — qui si guarda solo la direzione e
l'entita' della specificita' per regione, non la significativita'.

Uso:
    python3 pca_msi_region_markers.py
    python3 pca_msi_region_markers.py --top-n 10
    python3 pca_msi_region_markers.py --config msi_config.json

Richiede: pandas, numpy, matplotlib (oltre a pca_msi_analysis.py nella stessa cartella).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pca_msi_analysis import (
    REGION_PALETTE,
    load_average_file,
    load_run_config,
)

INK = "#0b0b0b"
MUTED = "#898781"


def map_avg_cols_to_labels(avg_cols: list[str], region_files: dict[str, str]) -> dict[str, str]:
    """Le colonne avg_<token> del file average derivano dal nome file SCiLS (es. 'avg_64191'
    da 'reg seg 64191 tes tot...csv'); qui si ricostruisce la corrispondenza con le etichette
    di regione usate ovunque nel progetto (es. 'R4_64191'), cercando il token nel nome file."""
    mapping = {}
    for col in avg_cols:
        token = col.replace("avg_", "")
        for label, fname in region_files.items():
            if token in fname:
                mapping[col] = label
                break
        else:
            mapping[col] = token
    return mapping


def compute_region_markers(
    avg_df: pd.DataFrame, region_files: dict[str, str], pseudocount: float
) -> pd.DataFrame:
    avg_cols = [c for c in avg_df.columns if c.startswith("avg_")]
    col_to_label = map_avg_cols_to_labels(avg_cols, region_files)

    rows = []
    for col in avg_cols:
        label = col_to_label[col]
        other_cols = [c for c in avg_cols if c != col]
        other_mean = avg_df[other_cols].mean(axis=1)
        log2fc = np.log2((avg_df[col] + pseudocount) / (other_mean + pseudocount))
        rows.append(
            pd.DataFrame(
                {
                    "region": label,
                    "mz": avg_df["mz"],
                    "avg_intensity_regione": avg_df[col],
                    "avg_intensity_altre_regioni": other_mean,
                    "log2fc": log2fc,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def plot_region_markers(df: pd.DataFrame, region_order: list[str], top_n: int, outdir: Path):
    n_regions = len(region_order)
    n_cols = 2
    n_rows = int(np.ceil(n_regions / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(11, 3.2 * n_rows), squeeze=False)

    for i, region in enumerate(region_order):
        ax = axes[i // n_cols][i % n_cols]
        top = df[df["region"] == region].sort_values("log2fc", ascending=False).head(top_n)
        top = top.sort_values("log2fc")  # ordine crescente per barh dal basso verso l'alto
        color = REGION_PALETTE[i % len(REGION_PALETTE)]
        ax.barh([f"{mz:.3f}" for mz in top["mz"]], top["log2fc"], color=color)
        ax.set_title(region, color=INK, fontsize=10)
        ax.set_xlabel("log2 fold change vs altre regioni", color=INK, fontsize=8)
        ax.tick_params(labelsize=7, colors=MUTED)
        ax.axvline(0, color=INK, linewidth=0.5)

    for j in range(n_regions, n_rows * n_cols):
        axes[j // n_cols][j % n_cols].axis("off")

    fig.suptitle(f"Top {top_n} analiti (m/z) caratteristici per regione", color=INK, y=1.0)
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "region_markers.svg", dpi=200, bbox_inches="tight")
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
    parser.add_argument("--top-n", type=int, default=10, help="Quanti m/z per regione mostrare")
    args = parser.parse_args()

    base_dir = Path(args.basedir).resolve()
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = base_dir / outdir
    (outdir / "figures").mkdir(parents=True, exist_ok=True)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)

    cfg = load_run_config(args.config, base_dir)
    region_order = list(cfg["region_files"].keys())

    print("1) Lettura file average (intensita' medie per regione, gia' calcolate da SCiLS)...")
    avg_df = load_average_file(base_dir / cfg["average_file"])

    print("\n2) Calcolo log2 fold change per regione (regione vs media delle altre)...")
    df = compute_region_markers(avg_df, cfg["region_files"], cfg["pseudocount"])
    out_path = outdir / "tables" / "region_markers.csv"
    df.sort_values(["region", "log2fc"], ascending=[True, False]).to_csv(out_path, index=False)

    for region in region_order:
        top = df[df["region"] == region].sort_values("log2fc", ascending=False).head(args.top_n)
        print(f"\n--- Top {args.top_n} m/z per {region} ---")
        print(top[["mz", "avg_intensity_regione", "avg_intensity_altre_regioni", "log2fc"]].to_string(index=False))

    print("\n3) Generazione grafico...")
    plot_region_markers(df, region_order, args.top_n, outdir)

    print(f"\nFatto. Tabella: {out_path}")
    print(f"Grafico: {outdir / 'figures' / 'region_markers.svg'}")


if __name__ == "__main__":
    main()
