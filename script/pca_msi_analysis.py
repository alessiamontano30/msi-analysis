"""
PCA comparativa tra regioni (cluster) da dati di imaging MS (MALDI), stile SCiLS Lab.

Ogni file "reg seg <N> tes tot-Total Ion Count.csv" contiene, per una singola regione
(cluster), l'intensita' di molte colonne m/z "fini" per ciascun pixel (riga = pixel/spot).
Le colonne fini sono raggruppate (dimensione variabile, non sempre 4) attorno a 45 valori
nominali di m/z: la media delle colonne di un gruppo coincide con il valore m/z riportato
nel file "reg seg tutte_average.csv". Questo script:

  1. Legge gli N file di regione (N e i nomi file vengono dalla configurazione, vedi --config
     sotto), raggruppa le colonne fini nei m/z nominali (usando il file average come
     riferimento/verifica) e costruisce una matrice pixel x m/z con l'etichetta di regione
     per ogni pixel (ogni pixel = un "replicato" della regione).
  2. Applica la normalizzazione richiesta: trasformazione log2 (con pseudocount) seguita
     da auto-scaling (centratura sulla media e scala sulla deviazione standard di ogni
     variabile/m-z, calcolate sull'intero pool di pixel).
  3. Esegue una PCA sui pixel e produce:
       - score plot (PC1 vs PC2, ed eventualmente altre coppie di PC) colorato per regione,
         con ellissi di confidenza al 95% per regione;
       - analisi statistica sui punteggi PCA: ANOVA one-way + post-hoc Tukey HSD per
         ciascuna PC, e MANOVA multivariata sulle prime PC, per verificare se le regioni
         si separano in modo statisticamente significativo (con relative dimensioni
         dell'effetto, dato l'enorme N di pixel che rende i p-value quasi sempre
         significativi anche per differenze piccole);
       - loading plot (PC1 vs PC2) con evidenziati gli analiti (m/z) a maggior impatto
         sulla separazione tra regioni, incrociati con le intensita' medie per regione
         del file average per indicare in quale regione l'analita' e' piu' abbondante.
  4. Salva tutte le tabelle (CSV) e le figure (PNG) in una cartella di output.

Uso:
    python3 pca_msi_analysis.py                          # campione pancreas di questo progetto (default)
    python3 pca_msi_analysis.py --outdir pca_output --top-n 15 --max-points-per-region 4000
    python3 pca_msi_analysis.py --config msi_config.json  # su un campione MSI diverso (vedi
                                                            # msi_config.example.json per lo schema)

Richiede: pandas, numpy, scikit-learn, scipy, statsmodels, matplotlib.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

from sklearn.decomposition import PCA
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.multivariate.manova import MANOVA


# ----------------------------------------------------------------------------
# Configurazione di default (file nella stessa cartella dello script)
# ----------------------------------------------------------------------------

DEFAULT_REGION_FILES = {
    "R1_28711": "reg seg 28711 tes tot-Total Ion Count.csv",
    "R2_44654": "reg seg 44654 tes tot-Total Ion Count.csv",
    "R3_55501": "reg seg 55501 tes tot-Total Ion Count.csv",
    "R4_64191": "reg seg 64191 tes tot-Total Ion Count.csv",
}
DEFAULT_AVERAGE_FILE = "reg seg tutte_average.csv"

MZ_GAP_DA = 0.05          # soglia (Da) per raggruppare colonne fini nello stesso m/z nominale
MZ_MATCH_TOL_DA = 0.01    # tolleranza per far corrispondere un gruppo al m/z nominale dell'average
PSEUDOCOUNT = 1.0         # costante additiva prima di log2, per gestire intensita' = 0


def load_run_config(config_path: str | Path | None, base_dir: Path) -> dict:
    """Carica la configurazione della run: mappa regione -> file, file average, soglie m/z.

    Senza --config (config_path=None), usa i default hardcoded sopra per il campione
    pancreas di questo progetto — comportamento invariato per gli script gia' validati.
    Per riusare il workflow su un campione MSI diverso, copiare `msi_config.example.json`,
    aggiornare 'region_files' (label -> nome file CSV di regione) e 'average_file', e passare
    il nuovo file con --config. 'mz_gap_da', 'mz_match_tol_da' e 'pseudocount' sono opzionali
    nel JSON: se assenti si usano gli stessi default di questo campione.
    """
    if config_path is None:
        return {
            "region_files": DEFAULT_REGION_FILES,
            "average_file": DEFAULT_AVERAGE_FILE,
            "mz_gap_da": MZ_GAP_DA,
            "mz_match_tol_da": MZ_MATCH_TOL_DA,
            "pseudocount": PSEUDOCOUNT,
        }
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = base_dir / config_path
    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)
    return {
        "region_files": cfg["region_files"],
        "average_file": cfg["average_file"],
        "mz_gap_da": cfg.get("mz_gap_da", MZ_GAP_DA),
        "mz_match_tol_da": cfg.get("mz_match_tol_da", MZ_MATCH_TOL_DA),
        "pseudocount": cfg.get("pseudocount", PSEUDOCOUNT),
    }


# ----------------------------------------------------------------------------
# Parsing dei file SCiLS (righe di commento "#", poi riga di intestazione "m/z;...")
# ----------------------------------------------------------------------------

def _find_header_row(path: Path) -> int:
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if line.startswith("m/z"):
                return i
    raise ValueError(f"Riga di intestazione 'm/z' non trovata in {path}")


def load_average_file(path: Path) -> pd.DataFrame:
    """Legge il file *_average.csv: una riga per m/z nominale, con intensita' media
    per regione, colore SCiLS e nome (se annotato)."""
    header_idx = _find_header_row(path)
    df = pd.read_csv(path, sep=";", skiprows=header_idx, decimal=".")
    df = df.rename(columns={"m/z": "mz"})
    avg_cols = [c for c in df.columns if c.startswith("Average intensity")]
    rename = {}
    for c in avg_cols:
        # "Average intensity (Peak Area) - reg seg 28711 tes tot - Total Ion Count" -> "28711"
        token = c.split(" - ")[1].replace("reg seg", "").replace("tes tot", "").strip()
        rename[c] = f"avg_{token}"
    df = df.rename(columns=rename)
    keep = ["mz", "Color", "Name"] + list(rename.values())
    return df[keep].sort_values("mz").reset_index(drop=True)


def _group_fine_mz(fine_mz: np.ndarray, gap_da: float = MZ_GAP_DA) -> list[np.ndarray]:
    """Raggruppa un array ordinato di m/z fini in blocchi consecutivi separati da gap
    piccoli (< gap_da): ogni blocco corrisponde a un m/z nominale unico."""
    groups = []
    current = [0]
    for i in range(1, len(fine_mz)):
        if fine_mz[i] - fine_mz[i - 1] < gap_da:
            current.append(i)
        else:
            groups.append(np.array(current))
            current = [i]
    groups.append(np.array(current))
    return groups


def load_region_pixel_matrix(
    path: Path,
    region_label: str,
    nominal_mz: np.ndarray,
    gap_da: float = MZ_GAP_DA,
    match_tol_da: float = MZ_MATCH_TOL_DA,
) -> pd.DataFrame:
    """Legge un file di regione e ritorna un DataFrame (pixel x N m/z nominali),
    con colonne = stringhe degli m/z (allineati a `nominal_mz`), piu' 'Region' e 'Spot'.
    L'intensita' di ogni m/z nominale e' la media delle colonne fini del suo gruppo.
    """
    header_idx = _find_header_row(path)
    raw = pd.read_csv(path, sep=";", skiprows=header_idx, decimal=".", index_col=0)
    raw.index.name = "Spot"

    fine_mz = raw.columns.astype(float).to_numpy()
    groups = _group_fine_mz(fine_mz, gap_da)

    if len(groups) != len(nominal_mz):
        raise ValueError(
            f"{path.name}: trovati {len(groups)} gruppi di m/z fini, attesi {len(nominal_mz)} "
            f"(dal file average). Controllare mz_gap_da."
        )

    values = raw.to_numpy(dtype=float)
    grouped = np.empty((values.shape[0], len(groups)), dtype=float)
    for gi, idx in enumerate(groups):
        group_mean_mz = fine_mz[idx].mean()
        if abs(group_mean_mz - nominal_mz[gi]) > match_tol_da:
            raise ValueError(
                f"{path.name}: gruppo {gi} ha m/z medio {group_mean_mz:.4f}, "
                f"non corrisponde al nominale atteso {nominal_mz[gi]:.4f}."
            )
        grouped[:, gi] = values[:, idx].mean(axis=1)

    out = pd.DataFrame(grouped, columns=[f"{mz:.3f}" for mz in nominal_mz], index=raw.index)
    out.insert(0, "Region", region_label)
    return out.reset_index()


def build_pixel_dataset(
    region_files: dict[str, str],
    average_path: Path,
    base_dir: Path,
    gap_da: float = MZ_GAP_DA,
    match_tol_da: float = MZ_MATCH_TOL_DA,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    avg_df = load_average_file(base_dir / average_path)
    nominal_mz = avg_df["mz"].to_numpy()

    frames = []
    for label, fname in region_files.items():
        df = load_region_pixel_matrix(base_dir / fname, label, nominal_mz, gap_da, match_tol_da)
        frames.append(df)
        print(f"  {label}: {len(df)} pixel letti da '{fname}'")

    combined = pd.concat(frames, ignore_index=True)
    return combined, avg_df


# ----------------------------------------------------------------------------
# Normalizzazione: log2 transform + auto-scaling (centratura media / dev. standard)
# ----------------------------------------------------------------------------

def preprocess(
    df: pd.DataFrame, mz_cols: list[str], pseudocount: float = PSEUDOCOUNT
) -> tuple[np.ndarray, pd.Series, pd.Series]:
    x = df[mz_cols].to_numpy(dtype=float)
    x_log2 = np.log2(x + pseudocount)

    mean = x_log2.mean(axis=0)
    std = x_log2.std(axis=0, ddof=1)
    std[std == 0] = 1.0  # evita divisione per zero per variabili costanti

    x_scaled = (x_log2 - mean) / std
    return x_scaled, pd.Series(mean, index=mz_cols), pd.Series(std, index=mz_cols)


# ----------------------------------------------------------------------------
# PCA
# ----------------------------------------------------------------------------

def run_pca(x_scaled: np.ndarray, n_components: int = 10) -> PCA:
    # svd_solver="full" evita un bug innocuo del BLAS "Accelerate" su macOS che genera
    # warning spuri (divide by zero / overflow) con il solver "covariance_eigh" di default;
    # i risultati numerici sono comunque identici tra i due solver.
    pca = PCA(n_components=min(n_components, x_scaled.shape[1]), svd_solver="full")
    pca.fit(x_scaled)
    return pca


def confidence_ellipse(ax, x, y, n_std=1.96, **kwargs):
    """Disegna un'ellisse di confidenza (default ~95%) per una nuvola di punti 2D."""
    if len(x) < 3:
        return
    cov = np.cov(x, y)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = eigvals.argsort()[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
    width, height = 2 * n_std * np.sqrt(eigvals)
    ellipse = Ellipse((np.mean(x), np.mean(y)), width, height, angle=angle, **kwargs)
    ax.add_patch(ellipse)


# ----------------------------------------------------------------------------
# Statistica sui punteggi PCA (differenze tra regioni)
# ----------------------------------------------------------------------------

def stats_on_scores(
    scores: np.ndarray, regions: pd.Series, n_pcs_univariate: int, n_pcs_manova: int, outdir: Path
):
    region_labels = regions.unique().tolist()

    # --- ANOVA one-way + Tukey HSD, per singola PC ---
    anova_rows = []
    tukey_frames = []
    for pc in range(n_pcs_univariate):
        pc_name = f"PC{pc + 1}"
        groups = [scores[regions.values == r, pc] for r in region_labels]
        f_val, p_val = stats.f_oneway(*groups)

        # eta squared (effect size) = SS_between / SS_total
        grand_mean = scores[:, pc].mean()
        ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
        ss_total = ((scores[:, pc] - grand_mean) ** 2).sum()
        eta_sq = ss_between / ss_total if ss_total > 0 else np.nan

        anova_rows.append(
            {"PC": pc_name, "F": f_val, "p_value": p_val, "eta_squared": eta_sq}
        )

        tukey = pairwise_tukeyhsd(endog=scores[:, pc], groups=regions.values)
        tukey_df = pd.DataFrame(
            data=tukey.summary().data[1:], columns=tukey.summary().data[0]
        )
        tukey_df.insert(0, "PC", pc_name)
        tukey_frames.append(tukey_df)

    anova_df = pd.DataFrame(anova_rows)
    tukey_all = pd.concat(tukey_frames, ignore_index=True)

    anova_df.to_csv(outdir / "tables" / "anova_per_PC.csv", index=False)
    tukey_all.to_csv(outdir / "tables" / "tukey_posthoc_per_PC.csv", index=False)

    # --- MANOVA multivariata sulle prime n_pcs_manova PC ---
    manova_df = pd.DataFrame(
        scores[:, :n_pcs_manova], columns=[f"PC{i+1}" for i in range(n_pcs_manova)]
    )
    manova_df["Region"] = regions.values
    formula = " + ".join(f"PC{i+1}" for i in range(n_pcs_manova)) + " ~ Region"
    manova = MANOVA.from_formula(formula, data=manova_df)
    manova_result = manova.mv_test()
    with open(outdir / "tables" / "manova_result.txt", "w") as f:
        f.write(str(manova_result))

    print("\n--- ANOVA one-way per PC (con eta squared) ---")
    print(anova_df.to_string(index=False))
    print(
        "\nNota: con N di pixel molto grande, i p-value tendono a essere ~0 anche per "
        "separazioni modeste; usare eta_squared (0=nessun effetto, 1=separazione totale) "
        "per valutare la rilevanza pratica."
    )

    return anova_df, tukey_all, manova_result


# ----------------------------------------------------------------------------
# Loadings: analiti a maggior impatto
# ----------------------------------------------------------------------------

def loadings_table(
    pca: PCA, mz_cols: list[str], avg_df: pd.DataFrame, region_files: dict, n_top: int, outdir: Path
) -> pd.DataFrame:
    loadings = pca.components_.T  # (n_variabili, n_componenti), autovettori unitari
    # "loading" in stile correlazione (structure coefficient): scala per sqrt(autovalore)
    structure_coef = loadings * np.sqrt(pca.explained_variance_)

    mz_values = np.array([float(c) for c in mz_cols])
    df = pd.DataFrame(
        {
            "mz": mz_values,
            "loading_PC1": loadings[:, 0],
            "loading_PC2": loadings[:, 1],
            "structure_coef_PC1": structure_coef[:, 0],
            "structure_coef_PC2": structure_coef[:, 1],
        }
    )
    df["loading_magnitude_PC1_PC2"] = np.sqrt(df["loading_PC1"] ** 2 + df["loading_PC2"] ** 2)

    # unisci con colore/nome e intensita' medie per regione dal file average (match su mz)
    avg_indexed = avg_df.set_index("mz")
    avg_cols = [c for c in avg_indexed.columns if c.startswith("avg_")]

    avg_mz_array = avg_indexed.index.to_numpy(dtype=float)

    def nearest_avg_row(mz):
        idx = np.abs(avg_mz_array - mz).argmin()
        return avg_indexed.iloc[idx]

    extra = df["mz"].apply(nearest_avg_row)
    df = pd.concat([df, extra.reset_index(drop=True)], axis=1)

    if avg_cols:
        df["region_maggior_intensita_media"] = df[avg_cols].idxmax(axis=1).str.replace("avg_", "", regex=False)

    df = df.sort_values("loading_magnitude_PC1_PC2", ascending=False).reset_index(drop=True)
    df.to_csv(outdir / "tables" / "pca_loadings_full.csv", index=False)

    top = df.head(n_top)
    top.to_csv(outdir / "tables" / "pca_loadings_top.csv", index=False)
    print(f"\n--- Top {n_top} analiti (m/z) per impatto su PC1/PC2 ---")
    print(
        top[
            ["mz", "loading_PC1", "loading_PC2", "loading_magnitude_PC1_PC2"]
            + (["region_maggior_intensita_media"] if avg_cols else [])
        ].to_string(index=False)
    )
    return df


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------

REGION_PALETTE = ["#1f78b4", "#e31a1c", "#33a02c", "#ff7f00", "#6a3d9a", "#a6cee3"]


def plot_scree(pca: PCA, outdir: Path):
    fig, ax = plt.subplots(figsize=(6, 4))
    n = len(pca.explained_variance_ratio_)
    ax.bar(range(1, n + 1), pca.explained_variance_ratio_ * 100, color="#1f78b4", label="% varianza")
    ax.plot(
        range(1, n + 1),
        np.cumsum(pca.explained_variance_ratio_) * 100,
        color="#e31a1c",
        marker="o",
        label="% cumulata",
    )
    ax.set_xlabel("Componente principale")
    ax.set_ylabel("% varianza spiegata")
    ax.set_title("Scree plot")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "scree_plot.svg", dpi=200)
    plt.close(fig)


def plot_score(
    scores: np.ndarray,
    regions: pd.Series,
    pca: PCA,
    outdir: Path,
    pcx: int = 0,
    pcy: int = 1,
    max_points_per_region: int | None = 4000,
    seed: int = 0,
):
    region_labels = regions.unique().tolist()
    fig, ax = plt.subplots(figsize=(7, 6))
    rng = np.random.default_rng(seed)

    for i, region in enumerate(region_labels):
        mask = regions.values == region
        x, y = scores[mask, pcx], scores[mask, pcy]
        color = REGION_PALETTE[i % len(REGION_PALETTE)]

        confidence_ellipse(ax, x, y, n_std=1.96, facecolor=color, alpha=0.15, edgecolor=color, linewidth=1.5)

        if max_points_per_region is not None and len(x) > max_points_per_region:
            sel = rng.choice(len(x), size=max_points_per_region, replace=False)
            x_plot, y_plot = x[sel], y[sel]
        else:
            x_plot, y_plot = x, y

        ax.scatter(x_plot, y_plot, s=4, alpha=0.35, color=color, label=f"{region} (n={mask.sum()})", linewidths=0)

    ax.set_xlabel(f"PC{pcx+1} ({pca.explained_variance_ratio_[pcx]*100:.1f}%)")
    ax.set_ylabel(f"PC{pcy+1} ({pca.explained_variance_ratio_[pcy]*100:.1f}%)")
    ax.set_title("PCA score plot per regione (pixel = replicati)\ncon ellissi di confidenza 95%")
    ax.axhline(0, color="grey", linewidth=0.5)
    ax.axvline(0, color="grey", linewidth=0.5)
    leg = ax.legend(markerscale=3, fontsize=8)
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    fig.tight_layout()
    fig.savefig(outdir / "figures" / f"score_plot_PC{pcx+1}_PC{pcy+1}.svg", dpi=200)
    plt.close(fig)


def plot_loadings(df_loadings: pd.DataFrame, pca: PCA, outdir: Path, n_top: int):
    fig, ax = plt.subplots(figsize=(7.5, 7))
    colors = df_loadings["Color"].fillna("#888888") if "Color" in df_loadings.columns else "#888888"
    ax.scatter(df_loadings["loading_PC1"], df_loadings["loading_PC2"], s=10, c=colors, alpha=0.6)

    top = df_loadings.head(n_top)
    top_colors = top["Color"].fillna("#888888") if "Color" in top.columns else "#cc0000"
    ax.scatter(top["loading_PC1"], top["loading_PC2"], s=40, c=top_colors, edgecolor="black", linewidth=0.7, zorder=3)
    for _, row in top.iterrows():
        ax.annotate(
            f"{row['mz']:.3f}",
            (row["loading_PC1"], row["loading_PC2"]),
            fontsize=7,
            xytext=(3, 3),
            textcoords="offset points",
        )

    ax.axhline(0, color="grey", linewidth=0.5)
    ax.axvline(0, color="grey", linewidth=0.5)
    ax.set_xlabel(f"Loading PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"Loading PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title(f"PCA loading plot — top {n_top} analiti evidenziati")
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "loading_plot.svg", dpi=200)
    plt.close(fig)

    # bar plot dei top loading per PC1 e PC2 separatamente
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, pc_col, title in zip(axes, ["loading_PC1", "loading_PC2"], ["PC1", "PC2"]):
        top_pc = df_loadings.reindex(df_loadings[pc_col].abs().sort_values(ascending=False).index).head(n_top)
        top_pc = top_pc.sort_values(pc_col)
        colors_pc = ["#1f78b4" if v > 0 else "#e31a1c" for v in top_pc[pc_col]]
        ax.barh([f"{mz:.3f}" for mz in top_pc["mz"]], top_pc[pc_col], color=colors_pc)
        ax.set_title(f"Top {n_top} m/z per |loading| su {title}")
        ax.set_xlabel(f"Loading {title}")
        ax.axvline(0, color="grey", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "loading_barplots.svg", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--basedir", type=str, default=".", help="Cartella contenente i file CSV")
    parser.add_argument("--outdir", type=str, default="pca_output", help="Cartella di output")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="JSON con {region_files, average_file, mz_gap_da?, mz_match_tol_da?, pseudocount?} per "
        "riusare il workflow su un campione diverso da questo pancreas (vedi msi_config.example.json). "
        "Senza --config, usa i default di questo campione (comportamento invariato).",
    )
    parser.add_argument("--top-n", type=int, default=15, help="Numero di analiti (m/z) da evidenziare nei loading")
    parser.add_argument(
        "--max-points-per-region",
        type=int,
        default=4000,
        help="Sottocampionamento SOLO per il rendering dello score plot (le statistiche usano tutti i pixel)",
    )
    parser.add_argument("--n-components", type=int, default=10, help="Numero di componenti principali da calcolare")
    parser.add_argument(
        "--n-pcs-univariate", type=int, default=3, help="Numero di PC su cui fare ANOVA+Tukey singolarmente"
    )
    parser.add_argument("--n-pcs-manova", type=int, default=2, help="Numero di PC da usare nella MANOVA congiunta")
    parser.add_argument(
        "--save-raw-matrix",
        action="store_true",
        help="Salva anche la matrice pixel x m/z non processata (pixel_matrix_raw.csv, puo' pesare >100MB)",
    )
    args = parser.parse_args()

    base_dir = Path(args.basedir).resolve()
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = base_dir / outdir
    (outdir / "tables").mkdir(parents=True, exist_ok=True)
    (outdir / "figures").mkdir(parents=True, exist_ok=True)

    cfg = load_run_config(args.config, base_dir)

    print("1) Lettura file di regione e file average...")
    combined, avg_df = build_pixel_dataset(
        cfg["region_files"], cfg["average_file"], base_dir,
        gap_da=cfg["mz_gap_da"], match_tol_da=cfg["mz_match_tol_da"],
    )
    mz_cols = [c for c in combined.columns if c not in ("Region", "Spot")]
    print(f"   Dataset totale: {len(combined)} pixel x {len(mz_cols)} m/z, regioni: {combined['Region'].unique().tolist()}")

    if args.save_raw_matrix:
        combined.to_csv(outdir / "tables" / "pixel_matrix_raw.csv", index=False)

    print("\n2) Normalizzazione: log2(x + %.1f) + auto-scaling (media/dev.std per variabile)..." % cfg["pseudocount"])
    x_scaled, mean_log2, std_log2 = preprocess(combined, mz_cols, pseudocount=cfg["pseudocount"])
    pd.DataFrame({"mean_log2": mean_log2, "std_log2": std_log2}).to_csv(outdir / "tables" / "scaling_parameters.csv")

    print("\n3) PCA sui pixel (ogni pixel = replicato della regione)...")
    pca = run_pca(x_scaled, n_components=args.n_components)
    scores = pca.transform(x_scaled)
    pd.DataFrame(
        scores, columns=[f"PC{i+1}" for i in range(scores.shape[1])]
    ).assign(Region=combined["Region"].values, Spot=combined["Spot"].values).to_csv(
        outdir / "tables" / "pca_scores.csv", index=False
    )
    var_ratio_df = pd.DataFrame(
        {
            "PC": [f"PC{i+1}" for i in range(len(pca.explained_variance_ratio_))],
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "cumulative_variance_ratio": np.cumsum(pca.explained_variance_ratio_),
        }
    )
    var_ratio_df.to_csv(outdir / "tables" / "pca_explained_variance.csv", index=False)
    print(var_ratio_df.head(5).to_string(index=False))

    print("\n4) Analisi statistica sui punteggi PCA (differenze tra regioni)...")
    stats_on_scores(scores, combined["Region"], args.n_pcs_univariate, args.n_pcs_manova, outdir)

    print("\n5) Loadings PCA e individuazione analiti a maggior impatto...")
    df_loadings = loadings_table(pca, mz_cols, avg_df, cfg["region_files"], args.top_n, outdir)

    print("\n6) Generazione grafici...")
    plot_scree(pca, outdir)
    plot_score(
        scores,
        combined["Region"],
        pca,
        outdir,
        pcx=0,
        pcy=1,
        max_points_per_region=args.max_points_per_region,
    )
    if scores.shape[1] > 2:
        plot_score(
            scores,
            combined["Region"],
            pca,
            outdir,
            pcx=0,
            pcy=2,
            max_points_per_region=args.max_points_per_region,
        )
    plot_loadings(df_loadings, pca, outdir, args.top_n)

    print(f"\nFatto. Risultati in: {outdir}")


if __name__ == "__main__":
    main()
