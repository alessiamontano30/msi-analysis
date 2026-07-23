"""
Selezione finale degli analiti (m/z) caratterizzanti, combinando un criterio STATISTICO e uno
BIOLOGICO, e visualizzazione a "dot plot" (x = analiti selezionati, y = le 4 regioni) per
vedere a colpo d'occhio come si comporta ciascun analita caratterizzante in tutte le regioni,
non solo in quella che lo rende significativo.

Criteri di selezione (entrambi richiesti, non alternativi):
  - STATISTICO: q-value < alpha (default 0.05) dal test per-analita SULLE PSEUDO-REPLICHE
    (pca_msi_fdr_pseudobulk.py — numerosita' onesta, non i pixel grezzi pseudo-replicati di
    pca_msi_fdr.py, i cui q-value sono tutti saturati a 0 e quindi inutili come filtro).
  - BIOLOGICO (entita' dell'effetto, non solo la sua significativita'):
      |log2 fold change| > log2fc_threshold (default 1, cioe' almeno un raddoppio/dimezzamento
      rispetto alla media delle altre regioni — da pca_msi_region_markers.py) IN ALMENO UNA
      regione, OPPURE eta^2-H > eta2_threshold (default 0.14, soglia convenzionale per un
      "effetto grande" secondo Cohen, estesa a eta^2 — da pca_msi_fdr_pseudobulk.py).

Questo script NON ricalcola i test da zero: legge le tabelle gia' prodotte da
pca_msi_fdr_pseudobulk.py e pca_msi_region_markers.py (stesso pattern gia' usato altrove nel
progetto, es. pca_heatmap.py che legge pca_loadings_top.csv). Vanno quindi rilanciati quei due
script PRIMA di questo, cosi' che le tabelle siano fresche (in particolare dopo aver cambiato
--n-clusters).

Dot plot: colore del pallino = log2FC di quell'analita in quella regione (blu = sotto la media
delle altre regioni, rosso = sopra); dimensione del pallino = eta^2-H dell'analita (quanto la
regione nel suo complesso spiega la varianza di quell'analita — stessa per tutte le 4 righe di
una colonna, e' una proprieta' dell'analita, non della singola regione). Gli analiti in ascissa
sono raggruppati per la regione che meglio li caratterizza (log2FC piu' alto), e ordinati per
log2FC decrescente entro ciascun gruppo.

Modalita' STEPWISE (--stepwise): su alcuni campioni tutti (o quasi tutti) gli analiti
passano gia' il criterio statistico (q<alpha per ognuno) — in quel caso e' il solo criterio
biologico a decidere chi entra nel dot plot, e alcuni analiti restano esclusi per un margine
piccolo (es. log2FC 0.87 contro una soglia di 1.0). Invece di scegliere a mano soglie piu'
permissive per tutti, --stepwise mantiene log2fc-threshold/eta2-threshold come soglia INIZIALE
(la piu' severa, tier 0) e per ciascun analita che non la supera la abbassa a step
(--log2fc-step, --eta2-step) fino a un massimo di --n-steps volte, senza scendere sotto un
pavimento minimo (--min-log2fc-threshold, --min-eta2-threshold) oltre il quale l'analita resta
escluso e viene segnalato come tale. Ogni analita selezionato porta con se' il tier/soglia che
lo ha fatto passare (colonne 'step', 'log2fc_threshold_used', 'eta2_threshold_used' nel CSV),
e il dot plot annota il tier accanto a ciascun m/z in ascissa, con una didascalia che elenca a
cosa corrisponde ogni tier effettivamente usato.

Uso:
    python3 pca_msi_characterizing_analytes.py
    python3 pca_msi_characterizing_analytes.py --alpha 0.05 --log2fc-threshold 1 --eta2-threshold 0.14
    python3 pca_msi_characterizing_analytes.py --stepwise --n-steps 2 --log2fc-step 0.2 --eta2-step 0.02
    python3 pca_msi_characterizing_analytes.py --config msi_config.json

Richiede: pandas, numpy, matplotlib. Non modifica ne' ricalcola pca_msi_fdr_pseudobulk.py /
pca_msi_region_markers.py: va rilanciato dopo di loro.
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
from matplotlib.cm import ScalarMappable

from pca_msi_analysis import load_run_config

DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#2a78d6", "#f0efec", "#e34948"], N=256
)
INK = "#0b0b0b"
MUTED = "#898781"


def build_merged_table(fdr_df: pd.DataFrame, markers_df: pd.DataFrame, region_order: list[str]) -> pd.DataFrame:
    pivot = markers_df.pivot(index="mz", columns="region", values="log2fc").reset_index()
    merged = fdr_df[["mz", "q_value", "effect_size"]].merge(pivot, on="mz", how="inner")

    region_cols = [r for r in region_order if r in merged.columns]
    merged["max_abs_log2fc"] = merged[region_cols].abs().max(axis=1)
    merged["best_region"] = merged[region_cols].idxmax(axis=1)
    merged["best_region_log2fc"] = merged[region_cols].max(axis=1)
    return merged


def _order_by_region(selected: pd.DataFrame, region_order: list[str]) -> pd.DataFrame:
    selected = selected.copy()
    selected["best_region"] = pd.Categorical(selected["best_region"], categories=region_order, ordered=True)
    selected = selected.sort_values(["best_region", "best_region_log2fc"], ascending=[True, False])
    return selected.reset_index(drop=True)


def select_by_threshold(
    merged: pd.DataFrame, region_order: list[str], alpha: float, log2fc_threshold: float, eta2_threshold: float
) -> pd.DataFrame:
    passes_stat = merged["q_value"] < alpha
    passes_bio = (merged["max_abs_log2fc"] > log2fc_threshold) | (merged["effect_size"] > eta2_threshold)
    return _order_by_region(merged[passes_stat & passes_bio], region_order)


def select_stepwise(
    merged: pd.DataFrame,
    region_order: list[str],
    alpha: float,
    log2fc_threshold: float,
    eta2_threshold: float,
    log2fc_step: float,
    eta2_step: float,
    n_steps: int,
    min_log2fc_threshold: float,
    min_eta2_threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Come select_by_threshold, ma se un analita statisticamente significativo (q<alpha) non
    supera la soglia biologica di tier 0 (log2fc_threshold/eta2_threshold, gli stessi default
    di select_by_threshold), la soglia viene abbassata a step (di log2fc_step/eta2_step per
    volta, fino a n_steps volte) finche' l'analita non la supera, senza scendere sotto
    min_log2fc_threshold/min_eta2_threshold. Ritorna (selezionati, esclusi) — gli esclusi sono
    gli analiti che restano sotto soglia anche al tier piu' permissivo consentito."""
    candidates = merged[merged["q_value"] < alpha].copy()

    steps, log2fc_used, eta2_used, ok = [], [], [], []
    for _, row in candidates.iterrows():
        found = False
        for k in range(n_steps + 1):
            lf_th = round(max(log2fc_threshold - k * log2fc_step, min_log2fc_threshold), 6)
            eta_th = round(max(eta2_threshold - k * eta2_step, min_eta2_threshold), 6)
            if row["max_abs_log2fc"] > lf_th or row["effect_size"] > eta_th:
                steps.append(k)
                log2fc_used.append(lf_th)
                eta2_used.append(eta_th)
                ok.append(True)
                found = True
                break
            if lf_th <= min_log2fc_threshold and eta_th <= min_eta2_threshold:
                break
        if not found:
            steps.append(np.nan)
            log2fc_used.append(np.nan)
            eta2_used.append(np.nan)
            ok.append(False)

    candidates["step"] = steps
    candidates["log2fc_threshold_used"] = log2fc_used
    candidates["eta2_threshold_used"] = eta2_used
    ok = np.array(ok)

    selected = _order_by_region(candidates[ok], region_order)
    excluded = candidates[~ok].drop(columns=["step", "log2fc_threshold_used", "eta2_threshold_used"])
    return selected, excluded


def select_top_n_per_region(merged: pd.DataFrame, region_order: list[str], alpha: float, top_n: int) -> pd.DataFrame:
    """Per ciascuna regione, i top_n m/z di cui e' 'best_region' (log2FC piu' alto li',
    tra i 4), ordinati per q-value crescente (piu' significativi prima) — non richiede una
    soglia sulla magnitudine (log2FC/eta2), solo che siano statisticamente significativi
    (q < alpha)."""
    candidates = merged[merged["q_value"] < alpha]
    chunks = [
        candidates[candidates["best_region"] == region]
        .sort_values(["q_value", "effect_size"], ascending=[True, False])
        .head(top_n)
        for region in region_order
    ]
    selected = pd.concat(chunks, ignore_index=True) if chunks else candidates.iloc[0:0]
    return _order_by_region(selected, region_order)


def plot_dotplot(
    selected: pd.DataFrame,
    region_order: list[str],
    outdir: Path,
    out_name: str = "characterizing_analytes_dotplot.svg",
    tier_legend_text: str | None = None,
):
    has_tiers = "step" in selected.columns and selected["step"].notna().any()
    mz_keys = [f"{mz:.3f}" for mz in selected["mz"]]
    if has_tiers:
        tick_labels = [f"{key} (T{int(step)})" for key, step in zip(mz_keys, selected["step"])]
    else:
        tick_labels = mz_keys
    n_mz = len(mz_keys)
    n_regions = len(region_order)

    x_idx = {mz: i for i, mz in enumerate(mz_keys)}
    y_idx = {r: i for i, r in enumerate(region_order)}

    xs, ys, colors, sizes = [], [], [], []
    for _, row in selected.iterrows():
        mz_label = f"{row['mz']:.3f}"
        for region in region_order:
            xs.append(x_idx[mz_label])
            ys.append(y_idx[region])
            colors.append(row[region])
            sizes.append(row["effect_size"])

    sizes = np.array(sizes)
    size_scaled = 40 + 360 * (sizes - sizes.min()) / max(sizes.max() - sizes.min(), 1e-9)
    vmax = max(abs(min(colors)), abs(max(colors)), 1e-9)

    fig_w = max(8, 0.42 * n_mz + 2.5)
    fig, ax = plt.subplots(figsize=(fig_w, 1.0 * n_regions + 2.0))

    sc = ax.scatter(
        xs, ys, c=colors, s=size_scaled, cmap=DIVERGING_CMAP, vmin=-vmax, vmax=vmax,
        edgecolors=INK, linewidths=0.4,
    )

    ax.set_xticks(range(n_mz))
    ax.set_xticklabels(tick_labels, rotation=90, fontsize=8)
    ax.set_yticks(range(n_regions))
    ax.set_yticklabels(region_order, fontsize=9)
    ax.set_xlim(-0.5, n_mz - 0.5)
    ax.set_ylim(-0.5, n_regions - 0.5)
    ax.invert_yaxis()
    ax.set_xlabel(
        "m/z (analiti caratterizzanti, raggruppati per regione)"
        + (" — (T#) = tier di soglia biologica che li ha ammessi, vedi didascalia" if has_tiers else ""),
        color=INK,
    )
    ax.set_ylabel("Regione", color=INK)
    ax.tick_params(colors=MUTED)
    ax.set_title(
        "Analiti caratterizzanti per regione\n"
        "colore = log2FC vs altre regioni, dimensione = eta²-H (effetto complessivo dell'analita)",
        color=INK,
    )

    cbar = fig.colorbar(ScalarMappable(norm=sc.norm, cmap=DIVERGING_CMAP), ax=ax, pad=0.02, fraction=0.04)
    cbar.set_label("log2FC", color=INK, fontsize=8)
    cbar.ax.tick_params(labelsize=7, colors=MUTED)

    legend_fontsize = 8
    legend_vals = np.linspace(sizes.min(), sizes.max(), 3)
    legend_sizes = 40 + 360 * (legend_vals - sizes.min()) / max(sizes.max() - sizes.min(), 1e-9)
    handles = [
        plt.scatter([], [], s=s, color=MUTED, edgecolors=INK, linewidths=0.4, label=f"{v:.2f}")
        for s, v in zip(legend_sizes, legend_vals)
    ]
    # matplotlib non allarga automaticamente lo spazio tra le voci di legenda in base alla
    # dimensione reale del marker: con pallini grandi si sovrappongono a meno di forzare
    # 'labelspacing' proporzionale al diametro del pallino piu' grande (in unita' di fontsize).
    max_diam_pt = 2 * np.sqrt(legend_sizes.max() / np.pi)
    labelspacing = max(1.5, max_diam_pt / legend_fontsize + 0.8)
    ax.legend(
        handles=handles, title="eta²-H", loc="upper left", bbox_to_anchor=(1.12, 1.0),
        frameon=False, fontsize=legend_fontsize, title_fontsize=legend_fontsize,
        labelspacing=labelspacing, handletextpad=1.2, borderaxespad=1.0,
    )

    fig.tight_layout()
    if tier_legend_text:
        fig.text(0.02, -0.02, tier_legend_text, fontsize=7, color=MUTED, ha="left", va="top", wrap=True)
    fig.savefig(outdir / "figures" / out_name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--basedir", type=str, default=".")
    parser.add_argument("--outdir", type=str, default="pca_output")
    parser.add_argument(
        "--config", type=str, default=None,
        help="JSON di configurazione (vedi msi_config.example.json), solo per ricavare l'ordine delle "
        "regioni; le tabelle di input restano quelle gia' calcolate da pca_msi_fdr_pseudobulk.py e "
        "pca_msi_region_markers.py.",
    )
    parser.add_argument("--fdr-table", type=str, default="pca_output/tables/fdr_pseudobulk_per_analyte.csv")
    parser.add_argument("--markers-table", type=str, default="pca_output/tables/region_markers.csv")
    parser.add_argument("--alpha", type=float, default=0.05, help="Soglia sul q-value (criterio statistico)")
    parser.add_argument("--log2fc-threshold", type=float, default=1.0, help="Soglia su |log2FC| (criterio biologico)")
    parser.add_argument("--eta2-threshold", type=float, default=0.14, help="Soglia su eta²-H (criterio biologico, effetto grande)")
    parser.add_argument(
        "--top-n-per-region", type=int, default=None,
        help="Se impostato (es. 10), ignora le soglie log2FC/eta2 e seleziona invece i top-N m/z "
        "per q-value (piu' significativi prima) tra quelli con q<alpha e 'best_region' uguale a "
        "ciascuna regione. Default: None = usa il criterio a soglia log2FC/eta2.",
    )
    parser.add_argument(
        "--stepwise", action="store_true",
        help="Invece di un'unica soglia biologica fissa, parte da --log2fc-threshold/--eta2-threshold "
        "(tier 0) e, per ogni analita statisticamente significativo che non la supera, la abbassa a "
        "step (--log2fc-step/--eta2-step) fino a --n-steps volte, senza scendere sotto "
        "--min-log2fc-threshold/--min-eta2-threshold. Utile quando (quasi) tutti gli analiti sono "
        "gia' statisticamente significativi e la soglia biologica fissa taglia fuori marker di poco "
        "sotto soglia. Incompatibile con --top-n-per-region.",
    )
    parser.add_argument("--n-steps", type=int, default=2, help="[--stepwise] Numero massimo di step di allentamento")
    parser.add_argument("--log2fc-step", type=float, default=0.2, help="[--stepwise] Riduzione di log2fc-threshold per step")
    parser.add_argument("--eta2-step", type=float, default=0.02, help="[--stepwise] Riduzione di eta2-threshold per step")
    parser.add_argument("--min-log2fc-threshold", type=float, default=0.1, help="[--stepwise] Pavimento minimo per log2fc-threshold")
    parser.add_argument("--min-eta2-threshold", type=float, default=0.02, help="[--stepwise] Pavimento minimo per eta2-threshold")
    args = parser.parse_args()

    if args.stepwise and args.top_n_per_region is not None:
        parser.error("--stepwise e --top-n-per-region sono incompatibili: scegline uno.")

    base_dir = Path(args.basedir).resolve()
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = base_dir / outdir
    (outdir / "figures").mkdir(parents=True, exist_ok=True)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)

    cfg = load_run_config(args.config, base_dir)
    region_order = list(cfg["region_files"].keys())

    fdr_path = Path(args.fdr_table)
    if not fdr_path.is_absolute():
        fdr_path = base_dir / fdr_path
    markers_path = Path(args.markers_table)
    if not markers_path.is_absolute():
        markers_path = base_dir / markers_path

    print(f"1) Lettura {fdr_path.name} (test statistico + FDR sulle pseudo-repliche)...")
    fdr_df = pd.read_csv(fdr_path)
    print(f"   Lettura {markers_path.name} (log2FC per regione vs le altre)...")
    markers_df = pd.read_csv(markers_path)

    merged = build_merged_table(fdr_df, markers_df, region_order)

    tier_legend_text = None
    excluded = None
    if args.stepwise:
        print(
            f"\n2) Selezione stepwise: q < {args.alpha} AND (|log2FC| > soglia OR eta²-H > soglia), "
            f"soglia che parte da ({args.log2fc_threshold}, {args.eta2_threshold}) [tier 0] e si abbassa "
            f"fino a {args.n_steps} volte (step {args.log2fc_step}/{args.eta2_step}, pavimento "
            f"{args.min_log2fc_threshold}/{args.min_eta2_threshold}) per gli analiti che non passano..."
        )
        selected, excluded = select_stepwise(
            merged, region_order, args.alpha, args.log2fc_threshold, args.eta2_threshold,
            args.log2fc_step, args.eta2_step, args.n_steps,
            args.min_log2fc_threshold, args.min_eta2_threshold,
        )
        suffix = "stepwise"
    elif args.top_n_per_region is not None:
        print(f"\n2) Selezione: top {args.top_n_per_region} m/z per regione per q-value (tra q < {args.alpha})...")
        selected = select_top_n_per_region(merged, region_order, args.alpha, args.top_n_per_region)
        suffix = f"top{args.top_n_per_region}perregion"
    else:
        print(
            f"\n2) Selezione: q < {args.alpha} AND (|log2FC| > {args.log2fc_threshold} "
            f"OR eta²-H > {args.eta2_threshold})..."
        )
        selected = select_by_threshold(
            merged, region_order, args.alpha, args.log2fc_threshold, args.eta2_threshold
        )
        suffix = "threshold"
    print(f"   {len(selected)}/{fdr_df['mz'].nunique()} analiti selezionati")

    if args.stepwise:
        tier_counts = selected["step"].value_counts().sort_index()
        legend_lines = ["Soglie stepwise effettivamente usate (T# = tier):"]
        tier_rows = []
        for step in range(args.n_steps + 1):
            lf_th = round(max(args.log2fc_threshold - step * args.log2fc_step, args.min_log2fc_threshold), 6)
            eta_th = round(max(args.eta2_threshold - step * args.eta2_step, args.min_eta2_threshold), 6)
            count = int(tier_counts.get(float(step), 0))
            tier_rows.append({"tier": f"T{step}", "log2fc_threshold": lf_th, "eta2_threshold": eta_th, "n_analytes": count})
            if count > 0:
                legend_lines.append(f"T{step}: log2FC>{lf_th:.2f} OR eta²>{eta_th:.3f} ({count} analiti)")
        n_excluded = len(excluded) if excluded is not None else 0
        tier_rows.append({
            "tier": "excluded", "log2fc_threshold": args.min_log2fc_threshold,
            "eta2_threshold": args.min_eta2_threshold, "n_analytes": n_excluded,
        })
        if n_excluded > 0:
            legend_lines.append(
                f"Esclusi anche al tier piu' permissivo ({n_excluded}): "
                + ", ".join(f"{mz:.3f}" for mz in excluded["mz"])
            )
        tier_legend_text = "\n".join(legend_lines)
        print("\n" + tier_legend_text)

        tier_summary_path = outdir / "tables" / "characterizing_analytes_stepwise_tiers.csv"
        pd.DataFrame(tier_rows).to_csv(tier_summary_path, index=False)
        print(f"\nTabella soglie per tier: {tier_summary_path}")
        if n_excluded > 0:
            excluded.to_csv(outdir / "tables" / "characterizing_analytes_stepwise_excluded.csv", index=False)

    out_path = outdir / "tables" / f"characterizing_analytes_{suffix}.csv"
    selected.to_csv(out_path, index=False)

    print("\n--- Analiti selezionati, per regione caratterizzata ---")
    for region in region_order:
        sub = selected[selected["best_region"] == region]
        print(f"\n{region} ({len(sub)} analiti):")
        print(sub[["mz", "q_value", "effect_size", "best_region_log2fc"]].to_string(index=False))

    if selected.empty:
        print("\nNessun analita soddisfa entrambi i criteri: nessun grafico generato. "
              "Prova ad allentare le soglie (--log2fc-threshold, --eta2-threshold).")
        return

    print("\n3) Generazione dot plot...")
    out_name = f"characterizing_analytes_{suffix}_dotplot.svg"
    plot_dotplot(selected, region_order, outdir, out_name=out_name, tier_legend_text=tier_legend_text)

    print(f"\nFatto. Tabella: {out_path}")
    print(f"Grafico: {outdir / 'figures' / out_name}")


if __name__ == "__main__":
    main()
