"""
Test statistico per-analita (per ciascuno dei 45 m/z) tra le regioni, con correzione per
confronti multipli via False Discovery Rate (Benjamini-Hochberg) -> q-value.

Perche' serve, in aggiunta a quanto gia' fatto in pca_msi_analysis.py: i loading della PCA
individuano gli analiti che pesano di piu' sulla separazione tra regioni, ma non sono un test
d'ipotesi — non danno un p-value per analita. Qui invece si testa ESPLICITAMENTE, per ciascuno
dei 45 m/z separatamente, se la sua intensita' (scalata) differisce tra le regioni (un test
omnibus a k gruppi). Fare questo su 45 variabili contemporaneamente pero' gonfia il rischio di
falsi positivi (multiple testing): con un singolo test a alpha=0.05 ci si aspetta ~2-3 falsi
positivi su 45 test anche se nessun analita fosse davvero diverso. La correzione FDR
(Benjamini-Hochberg, via statsmodels) converte i 45 p-value in q-value, che controllano la
proporzione attesa di falsi positivi tra i risultati dichiarati significativi — standard in
proteomica/metabolomica per tabelle di "differential abundance".

Test di default: Kruskal-Wallis (non parametrico, basato sui ranghi), non ANOVA. Motivo: nella
metodologia gia' validata per questo dataset (vedi memoria di progetto), la skewness dei dati
dopo log2+auto-scaling resta alta per diversi m/z (fino a ~2.4) — la mediana e' gia' preferita
alla media per lo stesso motivo nelle heatmap. Kruskal-Wallis confronta le distribuzioni via
ranghi ed e' piu' robusto a code lunghe/outlier del singolo pixel rispetto a un'ANOVA sui
valori grezzi (scalati). --test anova resta disponibile per chi preferisce restare coerente con
l'ANOVA gia' usata sui punteggi PCA in pca_msi_analysis.py.

Uso:
    python3 pca_msi_fdr.py                          # Kruskal-Wallis + FDR (default)
    python3 pca_msi_fdr.py --test anova
    python3 pca_msi_fdr.py --alpha 0.01
    python3 pca_msi_fdr.py --config msi_config.json  # su un campione diverso

Richiede: pandas, numpy, scipy, statsmodels, matplotlib (oltre a pca_msi_analysis.py nella
stessa cartella, di cui riusa le funzioni senza modificarlo).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import multipletests

from pca_msi_analysis import (
    build_pixel_dataset,
    preprocess,
    load_run_config,
)

INK = "#0b0b0b"
MUTED = "#898781"
SIG_COLOR = "#e34948"
NONSIG_COLOR = "#c9c7c0"


def per_analyte_test(
    scaled_df: pd.DataFrame, mz_cols: list[str], test: str
) -> pd.DataFrame:
    region_labels = scaled_df["Region"].unique().tolist()
    k = len(region_labels)
    n_total = len(scaled_df)

    rows = []
    for mz in mz_cols:
        groups = [scaled_df.loc[scaled_df["Region"] == r, mz].to_numpy() for r in region_labels]

        if test == "kruskal":
            stat, p_val = stats.kruskal(*groups)
            # eta-squared (H), effect size analoga a quella gia' usata per l'ANOVA sui
            # punteggi PCA (Tomczak & Tomczak 2014): (H - k + 1) / (n - k)
            effect = (stat - k + 1) / (n_total - k)
        else:
            stat, p_val = stats.f_oneway(*groups)
            grand_mean = scaled_df[mz].mean()
            ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
            ss_total = ((scaled_df[mz] - grand_mean) ** 2).sum()
            effect = ss_between / ss_total if ss_total > 0 else np.nan

        rows.append({"mz": float(mz), "statistic": stat, "p_value": p_val, "effect_size": effect})

    df = pd.DataFrame(rows)
    reject, q_values, _, _ = multipletests(df["p_value"].to_numpy(), method="fdr_bh")
    df["q_value"] = q_values
    df["significant"] = reject
    return df.sort_values("q_value").reset_index(drop=True)


def annotate_with_average(df: pd.DataFrame, avg_df: pd.DataFrame) -> pd.DataFrame:
    avg_indexed = avg_df.set_index("mz")
    avg_cols = [c for c in avg_indexed.columns if c.startswith("avg_")]
    if not avg_cols:
        return df
    avg_mz_array = avg_indexed.index.to_numpy(dtype=float)

    def nearest_avg_row(mz):
        idx = np.abs(avg_mz_array - mz).argmin()
        return avg_indexed.iloc[idx]

    extra = df["mz"].apply(nearest_avg_row)
    df = pd.concat([df.reset_index(drop=True), extra.reset_index(drop=True)], axis=1)
    df["region_maggior_intensita_media"] = df[avg_cols].idxmax(axis=1).str.replace("avg_", "", regex=False)
    return df


def plot_fdr(df: pd.DataFrame, alpha: float, test: str, outdir: Path, out_name: str = "fdr_per_analyte.svg"):
    # Con N di pixel molto grande, il q-value (come il p-value) tende a saturare a ~0 per
    # quasi tutti gli analiti anche con differenze modeste tra regioni (stesso fenomeno gia'
    # documentato per l'ANOVA sui punteggi PCA in pca_msi_analysis.py) — un grafico ordinato
    # per -log10(q) diventa quindi un muro di barre identiche, senza capacita' discriminante.
    # Si ordina invece per effect_size, che resta informativo indipendentemente da N.
    ordered = df.sort_values("effect_size", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7, max(4, 0.22 * len(ordered) + 1.5)))

    colors = [SIG_COLOR if s else NONSIG_COLOR for s in ordered["significant"]]
    y_pos = range(len(ordered))
    ax.barh(y_pos, ordered["effect_size"], color=colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{mz:.3f}" for mz in ordered["mz"]], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel(
        "effect size (eta²-H, Kruskal-Wallis)" if test == "kruskal" else "effect size (eta², ANOVA)",
        color=INK,
    )
    ax.set_ylabel("m/z", color=INK)
    ax.set_title(
        f"Test per-analita tra regioni ({test}) + FDR (Benjamini-Hochberg)\n"
        f"{ordered['significant'].sum()}/{len(ordered)} significativi a q<{alpha} — ordinati per effect size"
    )
    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=SIG_COLOR, label=f"significativo (q<{alpha})"),
            plt.Rectangle((0, 0), 1, 1, color=NONSIG_COLOR, label=f"non significativo (q≥{alpha})"),
        ],
        fontsize=8,
    )
    ax.tick_params(colors=MUTED)
    fig.tight_layout()
    fig.savefig(outdir / "figures" / out_name, dpi=200, bbox_inches="tight")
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
    parser.add_argument("--test", choices=["kruskal", "anova"], default="kruskal")
    parser.add_argument("--alpha", type=float, default=0.05, help="Soglia sul q-value per dichiarare significativo")
    parser.add_argument("--top-n", type=int, default=15, help="Quante righe stampare a schermo")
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

    scaled_df = pd.DataFrame(x_scaled, columns=mz_cols)
    scaled_df["Region"] = combined["Region"].values

    print(f"\n2) Test per-analita tra {scaled_df['Region'].nunique()} regioni "
          f"(test='{args.test}') su {len(mz_cols)} m/z...")
    df = per_analyte_test(scaled_df, mz_cols, args.test)

    print(f"\n3) Correzione FDR (Benjamini-Hochberg, alpha={args.alpha})...")
    df = annotate_with_average(df, avg_df)
    n_sig = int(df["significant"].sum())
    print(f"   {n_sig}/{len(df)} analiti significativi a q < {args.alpha}")

    out_path = outdir / "tables" / "fdr_per_analyte.csv"
    df.to_csv(out_path, index=False)

    cols_to_print = ["mz", "statistic", "p_value", "q_value", "effect_size", "significant"]
    if "region_maggior_intensita_media" in df.columns:
        cols_to_print.append("region_maggior_intensita_media")
    top_by_effect = df.sort_values("effect_size", ascending=False)
    print(f"\n--- Top {args.top_n} analiti per effect size ---")
    print(top_by_effect[cols_to_print].head(args.top_n).to_string(index=False))
    print(
        "\nNota: con N di pixel molto grande, il q-value tende a saturare a ~0 per quasi tutti "
        "gli analiti anche con differenze modeste tra regioni (stesso effetto gia' visto "
        "sull'ANOVA dei punteggi PCA) — la tabella CSV resta ordinata per q-value (convenzione "
        "FDR standard), ma per la rilevanza pratica usare effect_size, non il q-value in se'."
    )

    print("\n4) Generazione grafico...")
    plot_fdr(df, args.alpha, args.test, outdir)

    print(f"\nFatto. Tabella: {out_path}")
    print(f"Grafico: {outdir / 'figures' / 'fdr_per_analyte.svg'}")


if __name__ == "__main__":
    main()
